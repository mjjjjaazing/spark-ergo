// SM121 (GB10) FP8-Q x FP8 paged-KV causal prefill attention for Ergo TP4: GQA 8 (16 query / 2 KV heads per rank),
// head_dim 128, vLLM paged cache [num_blocks, block_size, kv_heads, 128] E4M3 with per-tensor q / k / v scales.
// Drop-in for the 2D prefill launches of vLLM's kernel_unified_attention (causal, optional sliding window, packed
// multi-request batches); see vllm_plugin/flash_prefill_fp8_sm121.py.
//
// One CTA = 8 query tokens x the 8 query heads of one KV head (64 MMA rows, 4 warps x 16 rows) x one KV split.
//   S = Q K^T   mma.m16n8k32 e4m3 x e4m3 -> f32. Q fragments stay in registers for the whole KV walk; K B-fragments
//               come from ldmatrix (non-trans) on 128-byte key rows.
//   softmax     base 2: P = 240 * 2^(s * eff - m), eff = softmax_scale * q_scale * k_scale * log2(e), one FFMA + one
//               ex2.approx per element; the O / l rescale is skipped while no row max of the warp grows (warp vote).
//   O += P V    P is quantized to E4M3 in registers (range [0, 240]). V B-fragments come from ldmatrix.trans (b16) +
//               two prmt per register: inside each 32-key step the key order is permuted identically in P (the S
//               accumulator order: keys 2t, 2t+1, 8+2t, 9+2t | 16+2t, 17+2t, 24+2t, 25+2t) and in V, and each
//               ldmatrix.trans gives the even-d and odd-d halves of a 16-wide d group as two n8 tiles. Each lane ends
//               up holding 4 consecutive d of O per d group.
//   KV stream   cp.async.cg ... L2::256B (no createpolicy: illegal on sm_121a), 16-byte chunks into XOR-swizzled
//               128-byte rows (conflict-free ldmatrix for both K and V), STAGES = 2 or 3, block table read per key
//               row one tile ahead (any power-of-two block_size), keys >= seq_len zero-filled (V NaN-safe).
//   order       grid is 1D: split fastest, then KV head, then q-block from the last (longest causal prefix) down.
//   split-KV    splits > 1: each split CTA writes FP32 partials (normalized O, log2-sum-exp); the last split of a
//               (q-block, KV head) to finish (atomic counter) merges them while they are still in L2: one launch.
//   P_SPLIT     "fp8x2": P = hi + lo, both E4M3 (lo = E4M3(f16(P) - hi)), one extra MMA per PV step. P error ~2^-8
//               instead of ~2^-4 relative; the ldmatrix / prmt work for V is shared.
// No dynamic SMEM attribute is needed: 3 stages x (8 KiB K + 8 KiB V) = 48 KiB.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int HEAD_DIM = 128;
constexpr int GQA = 8;
constexpr int BLOCK_Q = 8;                     // query tokens per CTA
constexpr int BLOCK_M = BLOCK_Q * GQA;         // 64 MMA rows: row = qi * 8 + head
constexpr int BLOCK_N = 64;                    // keys per tile
constexpr int WARPS = BLOCK_M / 16;
constexpr int THREADS = WARPS * 32;
constexpr int TILE_BYTES = BLOCK_N * HEAD_DIM; // 8 KiB
constexpr int STAGE_BYTES = 2 * TILE_BYTES;    // K + V
constexpr int MAX_SPLITS = 8;
constexpr float LOG2_P_SCALE = 7.906890595608519f; // log2(240)
constexpr float LOG2E = 1.4426950408889634f;
static_assert(THREADS * 4 == BLOCK_N * HEAD_DIM / 16, "each thread copies 4 K and 4 V chunks per tile");

struct Params {
    const uint8_t* q;
    const uint8_t* k;
    const uint8_t* v;
    __nv_bfloat16* out;
    float* part_o;    // [num_qb * kv_heads * splits][BLOCK_M][HEAD_DIM] (splits > 1)
    float* part_lse;  // [num_qb * kv_heads * splits][BLOCK_M]
    int* counters;    // [num_qb * kv_heads], zero on entry
    const int* block_table;
    const int* seq_lens;
    const int* qsl;
    const float* q_scale;
    const float* k_scale;
    const float* v_scale;
    float softmax_scale;
    int64_t sq0, sq1, so0, so1, sk0, sk1, sk2, sv0, sv1, sv2; // element strides (q / k / v bytes, out bf16)
    int bt_stride, num_seqs, num_qb, kv_heads, log2_bs, window, splits;
};

__device__ __forceinline__ float neg_inf() { return __uint_as_float(0xff800000u); }

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

// Byte offset of 16-byte chunk `chunk` (0..7) of 128-byte row `row`: 8 consecutive rows hit 8 distinct bank groups.
__device__ __forceinline__ int tile_off(int row, int chunk) { return (row << 7) + ((chunk ^ (row & 7)) << 4); }

__device__ __forceinline__ void cp_async_16(uint32_t dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes)
                 : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_trans(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_e4m3(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

// E4M3 (round to nearest, saturating) of x0 into the low byte and x1 into the high byte.
__device__ __forceinline__ uint32_t e4m3x2(float x0, float x1) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(x1), "f"(x0));
    return r;
}

// P_SPLIT low part of the same two elements: E4M3(f16(x) - hi), hi = the two E4M3 bytes e4m3x2 returned.
__device__ __forceinline__ uint32_t e4m3x2_lo(float x0, float x1, uint32_t hi) {
    uint32_t hi_h2, x_h2, r_h2;
    uint16_t lo;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(hi_h2) : "h"(static_cast<uint16_t>(hi)));
    asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(x_h2) : "f"(x1), "f"(x0));
    asm("sub.rn.f16x2 %0, %1, %2;\n" : "=r"(r_h2) : "r"(x_h2), "r"(hi_h2));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(lo) : "r"(r_h2));
    return lo;
}

__device__ __forceinline__ uint32_t bf16x2(float lo, float hi) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Row `e` (0: c0/c1 = MMA row g, 2: c2/c3 = row g + 8) of the O accumulators -> 128 BF16 at dst (4 per d group).
__device__ __forceinline__ void store_row_bf16(__nv_bfloat16* dst, const float (&acc)[8][2][4], int e, float inv, int t) {
#pragma unroll
    for (int dg = 0; dg < 8; ++dg) {
        const uint2 v = make_uint2(bf16x2(acc[dg][0][e] * inv, acc[dg][1][e] * inv),
                                   bf16x2(acc[dg][0][e + 1] * inv, acc[dg][1][e + 1] * inv));
        *reinterpret_cast<uint2*>(dst + dg * 16 + t * 4) = v;
    }
}

__device__ __forceinline__ void store_row_f32(float* dst, const float (&acc)[8][2][4], int e, float inv, int t) {
#pragma unroll
    for (int dg = 0; dg < 8; ++dg) {
        *reinterpret_cast<float4*>(dst + dg * 16 + t * 4) =
            make_float4(acc[dg][0][e] * inv, acc[dg][1][e] * inv, acc[dg][0][e + 1] * inv, acc[dg][1][e + 1] * inv);
    }
}

template <int STAGES, bool P_SPLIT>
__global__ void __launch_bounds__(THREADS, 2) flash_prefill_fp8_sm121(const Params p) {
    static_assert(STAGES == 2 || STAGES == 3, "2 or 3 cp.async stages");
    static_assert(STAGES * STAGE_BYTES <= 48 * 1024, "stays under the default dynamic SMEM limit");
    extern __shared__ __align__(128) uint8_t smem[]; // no static SMEM, so the stage ring starts at offset 0

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    // ---- (q-block, KV head, split), longest causal prefix first -------------------------------------------------
    const int splits = p.splits;
    const int split = blockIdx.x % splits;
    const int pair_rev = blockIdx.x / splits;
    const int kvh = pair_rev % p.kv_heads;
    const int qb = p.num_qb - 1 - pair_rev / p.kv_heads;

    // vLLM's q-block numbering: sequence s owns q-blocks [qsl[s] / BLOCK_Q + s, qsl[s + 1] / BLOCK_Q + s + 1).
    int lo = 0, hi = p.num_seqs - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (__ldg(p.qsl + mid) / BLOCK_Q + mid <= qb) lo = mid;
        else hi = mid - 1;
    }
    const int seq = lo;
    const int q_begin = __ldg(p.qsl + seq);
    const int q_len = __ldg(p.qsl + seq + 1) - q_begin;
    const int q0 = (qb - (q_begin / BLOCK_Q + seq)) * BLOCK_Q;
    if (q0 >= q_len) return; // padding q-block: CTA-uniform, same for every split (counter untouched)

    const int seq_len = __ldg(p.seq_lens + seq);
    const int n_valid = min(BLOCK_Q, q_len - q0);
    const int p_min = seq_len - q_len + q0; // absolute position of query q0
    const int p_max = p_min + n_valid - 1;
    const int window = p.window;
    const int tile_lo = (window > 0 ? max(0, p_min - window + 1) : 0) / BLOCK_N;
    const int n_tiles = p_max / BLOCK_N - tile_lo + 1;
    const int t_begin = tile_lo + int(int64_t(n_tiles) * split / splits);
    const int t_end = tile_lo + int(int64_t(n_tiles) * (split + 1) / splits);

    // This lane's two MMA rows: g -> (query 2 * warp, head g), g + 8 -> (query 2 * warp + 1, head g).
    const int qi_a = 2 * warp;
    const int qi_b = qi_a + 1;
    const bool valid_a = qi_a < n_valid;
    const bool valid_b = qi_b < n_valid;
    const int pos_a = min(p_min + qi_a, p_max); // padding rows (last q-block only) clamp to p_max = seq_len - 1
    const int pos_b = min(p_min + qi_b, p_max);
    const int head = kvh * GQA + g;

    uint32_t qf[4][4];
    {
        const uint8_t* qa = p.q + int64_t(q_begin + q0 + (valid_a ? qi_a : 0)) * p.sq0 + int64_t(head) * p.sq1;
        const uint8_t* qb_row = p.q + int64_t(q_begin + q0 + (valid_b ? qi_b : 0)) * p.sq0 + int64_t(head) * p.sq1;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int c = ks * 32 + t * 4;
            qf[ks][0] = valid_a ? __ldg(reinterpret_cast<const unsigned int*>(qa + c)) : 0u;
            qf[ks][1] = valid_b ? __ldg(reinterpret_cast<const unsigned int*>(qb_row + c)) : 0u;
            qf[ks][2] = valid_a ? __ldg(reinterpret_cast<const unsigned int*>(qa + c + 16)) : 0u;
            qf[ks][3] = valid_b ? __ldg(reinterpret_cast<const unsigned int*>(qb_row + c + 16)) : 0u;
        }
    }
    const float eff = p.softmax_scale * __ldg(p.q_scale) * __ldg(p.k_scale) * LOG2E;

    // ---- paged KV loader: thread -> chunk tid & 7 of rows tid / 8 + 16 i -----------------------------------------
    const int ld_row = tid >> 3;
    const int ld_chunk = tid & 7;
    const int* bt = p.block_table + int64_t(seq) * p.bt_stride;
    const int bs_mask = (1 << p.log2_bs) - 1;
    const uint8_t* k_src = p.k + int64_t(kvh) * p.sk2 + ld_chunk * 16;
    const uint8_t* v_src = p.v + int64_t(kvh) * p.sv2 + ld_chunk * 16;
    const uint32_t sbase = smem_u32(smem);
    const uint32_t ld_dst = sbase + tile_off(ld_row, ld_chunk); // + i * 16 rows keeps the swizzle (row & 7)

    int pages[4];
    auto fetch_pages = [&](int tile) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int key = tile * BLOCK_N + ld_row + 16 * i;
            pages[i] = (tile < t_end && key < seq_len) ? __ldg(bt + (key >> p.log2_bs)) : -1;
        }
    };
    auto issue = [&](int tile, int stage) {
        if (tile < t_end) {
            const uint32_t dst = ld_dst + stage * STAGE_BYTES;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const bool ok = pages[i] >= 0;
                const int64_t page = ok ? pages[i] : 0;
                const int64_t slot = (tile * BLOCK_N + ld_row + 16 * i) & bs_mask;
                cp_async_16(dst + i * 16 * 128, k_src + (page * p.sk0 + slot * p.sk1) * ok, ok ? 16 : 0);
                cp_async_16(dst + TILE_BYTES + i * 16 * 128, v_src + (page * p.sv0 + slot * p.sv1) * ok, ok ? 16 : 0);
            }
        }
        cp_async_commit();
    };

    float acc[8][2][4];
#pragma unroll
    for (int dg = 0; dg < 8; ++dg)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[dg][h][e] = 0.0f;
    float m_a = neg_inf(), m_b = neg_inf(), l_a = 0.0f, l_b = 0.0f;

    fetch_pages(t_begin);
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        issue(t_begin + s, s);
        fetch_pages(t_begin + s + 1);
    }

    int rd_stage = 0;
    int wr_stage = STAGES - 1;
    for (int tile = t_begin; tile < t_end; ++tile) {
        cp_async_wait<STAGES - 2>();
        __syncthreads(); // tile landed for every thread; every warp is done with the stage written below
        issue(tile + STAGES - 1, wr_stage);
        fetch_pages(tile + STAGES);
        wr_stage = wr_stage == STAGES - 1 ? 0 : wr_stage + 1;
        const uint32_t k_base = sbase + rd_stage * STAGE_BYTES;
        const uint32_t v_base = k_base + TILE_BYTES;
        rd_stage = rd_stage == STAGES - 1 ? 0 : rd_stage + 1;

        // S = Q K^T: n-tile j = keys 8j..8j+7; one ldmatrix.x4 = 4 chunks (2 k32 steps) of 8 key rows.
        float s[8][4];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                uint32_t b0, b1, b2, b3;
                ldsm_x4(k_base + tile_off(j * 8 + (lane & 7), half * 4 + (lane >> 3)), b0, b1, b2, b3);
                mma_e4m3(s[j], qf[2 * half], b0, b1);
                mma_e4m3(s[j], qf[2 * half + 1], b2, b3);
            }
        }

        // Causal / window / seq_len mask, only on tiles not fully visible to all 8 query positions (CTA-uniform).
        const int k0 = tile * BLOCK_N;
        if (k0 + BLOCK_N - 1 > p_min || (window > 0 && k0 <= p_max - window)) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int key = k0 + j * 8 + t * 2 + (e & 1);
                    const int pos = e < 2 ? pos_a : pos_b;
                    if (key > pos || (window > 0 && key <= pos - window)) s[j][e] = neg_inf();
                }
            }
        }

        // Online softmax (base 2).
        float mx_a = neg_inf(), mx_b = neg_inf();
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            mx_a = fmaxf(mx_a, fmaxf(s[j][0], s[j][1]));
            mx_b = fmaxf(mx_b, fmaxf(s[j][2], s[j][3]));
        }
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 1));
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 2));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 1));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 2));
        const float mn_a = fmaxf(m_a, mx_a * eff);
        const float mn_b = fmaxf(m_b, mx_b * eff);
        if (__any_sync(0xffffffffu, mn_a > m_a || mn_b > m_b)) {
            const float al_a = mn_a > m_a ? (m_a == neg_inf() ? 0.0f : ex2(m_a - mn_a)) : 1.0f;
            const float al_b = mn_b > m_b ? (m_b == neg_inf() ? 0.0f : ex2(m_b - mn_b)) : 1.0f;
            l_a *= al_a;
            l_b *= al_b;
#pragma unroll
            for (int dg = 0; dg < 8; ++dg)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    acc[dg][h][0] *= al_a;
                    acc[dg][h][1] *= al_a;
                    acc[dg][h][2] *= al_b;
                    acc[dg][h][3] *= al_b;
                }
        }
        m_a = mn_a;
        m_b = mn_b;
        const float sub_a = (m_a == neg_inf() ? 0.0f : m_a) - LOG2_P_SCALE;
        const float sub_b = (m_b == neg_inf() ? 0.0f : m_b) - LOG2_P_SCALE;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s[j][0] = ex2(fmaf(s[j][0], eff, -sub_a));
            s[j][1] = ex2(fmaf(s[j][1], eff, -sub_a));
            s[j][2] = ex2(fmaf(s[j][2], eff, -sub_b));
            s[j][3] = ex2(fmaf(s[j][3], eff, -sub_b));
            l_a += s[j][0] + s[j][1];
            l_b += s[j][2] + s[j][3];
        }

        // O += P V, one 32-key step kb at a time. A fragment bytes: a0 = row g keys (2t, 2t+1, 8+2t, 9+2t),
        // a1 = row g + 8 same keys, a2 / a3 = the same plus 16.
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            uint32_t pa[4], plo[4];
            const int j0 = 4 * kb;
            const uint32_t h0 = e4m3x2(s[j0][0], s[j0][1]), h1 = e4m3x2(s[j0 + 1][0], s[j0 + 1][1]);
            const uint32_t h2 = e4m3x2(s[j0][2], s[j0][3]), h3 = e4m3x2(s[j0 + 1][2], s[j0 + 1][3]);
            const uint32_t h4 = e4m3x2(s[j0 + 2][0], s[j0 + 2][1]), h5 = e4m3x2(s[j0 + 3][0], s[j0 + 3][1]);
            const uint32_t h6 = e4m3x2(s[j0 + 2][2], s[j0 + 2][3]), h7 = e4m3x2(s[j0 + 3][2], s[j0 + 3][3]);
            pa[0] = h0 | (h1 << 16);
            pa[1] = h2 | (h3 << 16);
            pa[2] = h4 | (h5 << 16);
            pa[3] = h6 | (h7 << 16);
            if constexpr (P_SPLIT) {
                plo[0] = e4m3x2_lo(s[j0][0], s[j0][1], h0) | (e4m3x2_lo(s[j0 + 1][0], s[j0 + 1][1], h1) << 16);
                plo[1] = e4m3x2_lo(s[j0][2], s[j0][3], h2) | (e4m3x2_lo(s[j0 + 1][2], s[j0 + 1][3], h3) << 16);
                plo[2] = e4m3x2_lo(s[j0 + 2][0], s[j0 + 2][1], h4) | (e4m3x2_lo(s[j0 + 3][0], s[j0 + 3][1], h5) << 16);
                plo[3] = e4m3x2_lo(s[j0 + 2][2], s[j0 + 2][3], h6) | (e4m3x2_lo(s[j0 + 3][2], s[j0 + 3][3], h7) << 16);
            }
#pragma unroll
            for (int dg = 0; dg < 8; ++dg) {
                // Matrix i = keys 32kb + 8i .. +7, d 16dg .. 16dg+15; lane gets (key 2t | 2t+1) x (d 2g | 2g+1).
                uint32_t r0, r1, r2, r3;
                ldsm_x4_trans(v_base + tile_off(kb * 32 + lane, dg), r0, r1, r2, r3);
                const uint32_t b0e = __byte_perm(r0, r1, 0x6420), b0o = __byte_perm(r0, r1, 0x7531);
                const uint32_t b1e = __byte_perm(r2, r3, 0x6420), b1o = __byte_perm(r2, r3, 0x7531);
                mma_e4m3(acc[dg][0], pa, b0e, b1e); // n = g <-> d = 16dg + 2g
                mma_e4m3(acc[dg][1], pa, b0o, b1o); // n = g <-> d = 16dg + 2g + 1
                if constexpr (P_SPLIT) {
                    mma_e4m3(acc[dg][0], plo, b0e, b1e);
                    mma_e4m3(acc[dg][1], plo, b0o, b1o);
                }
            }
        }
    }
    cp_async_wait<0>();

    l_a += __shfl_xor_sync(0xffffffffu, l_a, 1);
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 2);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 1);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 2);
    const float v_scale = __ldg(p.v_scale);
    const float inv_a = l_a > 0.0f ? v_scale / l_a : 0.0f;
    const float inv_b = l_b > 0.0f ? v_scale / l_b : 0.0f;

    if (splits == 1) {
        if (valid_a) store_row_bf16(p.out + int64_t(q_begin + q0 + qi_a) * p.so0 + int64_t(head) * p.so1, acc, 0, inv_a, t);
        if (valid_b) store_row_bf16(p.out + int64_t(q_begin + q0 + qi_b) * p.so0 + int64_t(head) * p.so1, acc, 2, inv_b, t);
        return;
    }

    // ---- split-KV: partials, then the last split of this (q-block, KV head) merges ---------------------------------
    const int64_t pair = int64_t(qb) * p.kv_heads + kvh;
    float* po = p.part_o + pair * splits * (BLOCK_M * HEAD_DIM);
    float* pl = p.part_lse + pair * splits * BLOCK_M;
    const int row_a = warp * 16 + g;
    const int row_b = row_a + 8;
    store_row_f32(po + (int64_t(split) * BLOCK_M + row_a) * HEAD_DIM, acc, 0, inv_a, t);
    store_row_f32(po + (int64_t(split) * BLOCK_M + row_b) * HEAD_DIM, acc, 2, inv_b, t);
    if (t == 0) {
        // log2 of sum_j 2^(s_j * eff): P carries 2^-sub, so lse = sub + log2(l).
        pl[split * BLOCK_M + row_a] = l_a > 0.0f ? (m_a - LOG2_P_SCALE) + __log2f(l_a) : neg_inf();
        pl[split * BLOCK_M + row_b] = l_b > 0.0f ? (m_b - LOG2_P_SCALE) + __log2f(l_b) : neg_inf();
    }
    int* s_last = reinterpret_cast<int*>(smem); // the stage ring is idle: every warp passed the barrier below
    __threadfence();
    __syncthreads();
    if (tid == 0) *s_last = atomicAdd(p.counters + pair, 1) == splits - 1;
    __syncthreads();
    if (!*s_last) return;
    __threadfence();

    for (int idx = tid; idx < BLOCK_M * (HEAD_DIM / 4); idx += THREADS) {
        const int row = idx >> 5;
        const int dq = idx & 31;
        const int qi = row >> 3;
        if (qi >= n_valid) continue;
        float lse[MAX_SPLITS];
        float mx = neg_inf();
#pragma unroll
        for (int sp = 0; sp < MAX_SPLITS; ++sp) {
            lse[sp] = sp < splits ? __ldcg(pl + sp * BLOCK_M + row) : neg_inf();
            mx = fmaxf(mx, lse[sp]);
        }
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float wsum = 0.0f;
#pragma unroll
        for (int sp = 0; sp < MAX_SPLITS; ++sp) {
            if (sp < splits && lse[sp] > neg_inf()) {
                const float w = ex2(lse[sp] - mx);
                const float4 v = __ldcg(reinterpret_cast<const float4*>(po + (int64_t(sp) * BLOCK_M + row) * HEAD_DIM) + dq);
                o.x += w * v.x;
                o.y += w * v.y;
                o.z += w * v.z;
                o.w += w * v.w;
                wsum += w;
            }
        }
        const float inv = wsum > 0.0f ? 1.0f / wsum : 0.0f;
        __nv_bfloat16* dst = p.out + int64_t(q_begin + q0 + qi) * p.so0 + int64_t(kvh * GQA + (row & 7)) * p.so1 + dq * 4;
        *reinterpret_cast<uint2*>(dst) = make_uint2(bf16x2(o.x * inv, o.y * inv), bf16x2(o.z * inv, o.w * inv));
    }
}

template <int STAGES, bool P_SPLIT>
cudaError_t launch(const Params& p, int grid, cudaStream_t stream) {
    flash_prefill_fp8_sm121<STAGES, P_SPLIT><<<grid, THREADS, STAGES * STAGE_BYTES, stream>>>(p);
    return cudaGetLastError();
}

template <int STAGES, bool P_SPLIT>
int occupancy() {
    int n = -1;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, flash_prefill_fp8_sm121<STAGES, P_SPLIT>, THREADS,
                                                      STAGES * STAGE_BYTES) != cudaSuccess) {
        return -1;
    }
    return n;
}

bool misaligned(const void* ptr, int64_t bytes) { return reinterpret_cast<uintptr_t>(ptr) % bytes != 0; }

} // namespace

// q [tokens, kv_heads * 8, 128] E4M3; k / v [blocks, block_size, kv_heads, 128] E4M3; out [tokens, kv_heads * 8, 128]
// BF16; strides in elements (last dim contiguous). block_table int32 [num_seqs, bt_stride-strided], seq_lens int32
// [num_seqs] (cached + new keys), query_start_loc int32 [num_seqs + 1]; q / k / v_scale: device FP32 scalars.
// window: 0 = global, else keep keys with pos - key < window (vLLM SLIDING_WINDOW). splits > 1 needs FP32 part_o
// [pairs * splits * 64 * 128], FP32 part_lse [pairs * splits * 64] and zeroed int32 counters [pairs], pairs =
// (total_q / 8 + num_seqs) * kv_heads. Returns nullptr or an error string.
extern "C" const char* spark_ergo_flash_prefill_fp8_sm121(
    const void* q, const void* k, const void* v, void* out, void* part_o, void* part_lse, void* counters,
    const void* block_table, const void* seq_lens, const void* query_start_loc, const void* q_scale,
    const void* k_scale, const void* v_scale, float softmax_scale, int64_t sq0, int64_t sq1, int64_t so0,
    int64_t so1, int64_t sk0, int64_t sk1, int64_t sk2, int64_t sv0, int64_t sv1, int64_t sv2, int bt_stride,
    int num_seqs, int total_q, int kv_heads, int block_size, int window, int splits, int stages, int p_split,
    cudaStream_t stream
) {
    if (!q || !k || !v || !out || !block_table || !seq_lens || !query_start_loc || !q_scale || !k_scale || !v_scale)
        return "flash_prefill_fp8_sm121: null pointer";
    if (num_seqs < 1 || total_q < 0 || kv_heads < 1 || window < 0 || bt_stride < 0)
        return "flash_prefill_fp8_sm121: bad num_seqs / total_q / kv_heads / window / bt_stride";
    if (block_size < 1 || (block_size & (block_size - 1))) return "flash_prefill_fp8_sm121: block_size must be a power of two";
    if (splits < 1 || splits > MAX_SPLITS) return "flash_prefill_fp8_sm121: splits must be 1..8";
    if (splits > 1 && (!part_o || !part_lse || !counters)) return "flash_prefill_fp8_sm121: splits > 1 needs scratch";
    if (stages != 2 && stages != 3) return "flash_prefill_fp8_sm121: stages must be 2 or 3";
    if (p_split != 0 && p_split != 1) return "flash_prefill_fp8_sm121: p_split must be 0 or 1";
    if (misaligned(k, 16) || misaligned(v, 16) || sk0 % 16 || sk1 % 16 || sk2 % 16 || sv0 % 16 || sv1 % 16 || sv2 % 16)
        return "flash_prefill_fp8_sm121: k / v cache and strides must be 16-byte aligned";
    if (misaligned(q, 4) || sq0 % 4 || sq1 % 4) return "flash_prefill_fp8_sm121: q and its strides must be 4-byte aligned";
    if (misaligned(out, 8) || so0 % 4 || so1 % 4) return "flash_prefill_fp8_sm121: out must be 8-byte aligned, strides % 4";
    if (total_q == 0) return nullptr;
    const int64_t num_qb = int64_t(total_q) / BLOCK_Q + num_seqs;
    const int64_t grid = num_qb * kv_heads * splits;
    if (grid > 0x7fffffff) return "flash_prefill_fp8_sm121: grid too large";

    int log2_bs = 0;
    while ((1 << log2_bs) < block_size) ++log2_bs;
    Params p{
        static_cast<const uint8_t*>(q), static_cast<const uint8_t*>(k), static_cast<const uint8_t*>(v),
        static_cast<__nv_bfloat16*>(out), static_cast<float*>(part_o), static_cast<float*>(part_lse),
        static_cast<int*>(counters), static_cast<const int*>(block_table), static_cast<const int*>(seq_lens),
        static_cast<const int*>(query_start_loc), static_cast<const float*>(q_scale),
        static_cast<const float*>(k_scale), static_cast<const float*>(v_scale), softmax_scale,
        sq0, sq1, so0, so1, sk0, sk1, sk2, sv0, sv1, sv2,
        bt_stride, num_seqs, int(num_qb), kv_heads, log2_bs, window, splits,
    };
    cudaError_t err;
    if (stages == 2) err = p_split ? launch<2, true>(p, int(grid), stream) : launch<2, false>(p, int(grid), stream);
    else err = p_split ? launch<3, true>(p, int(grid), stream) : launch<3, false>(p, int(grid), stream);
    return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}

// Resident CTAs per SM for (stages, p_split), -1 on error.
extern "C" int spark_ergo_flash_prefill_fp8_sm121_occupancy(int stages, int p_split) {
    if (stages == 2) return p_split ? occupancy<2, true>() : occupancy<2, false>();
    if (stages == 3) return p_split ? occupancy<3, true>() : occupancy<3, false>();
    return -1;
}
