// Prefill RDMA ring (M20 lever 1): zero-SM, dual-rail RoCE transport for the TP4 prefill collectives.
//
// Python side and protocol: spark_ergo/vllm_plugin/prefill_rdma_ring.py. This file is the transport only:
//   * one pinned UMA region per rank (cudaHostAlloc mapped; host pointer == device pointer on GB10), registered on
//     the four ring4 endpoints ep[n][r] (n = 0 CW to rank + 1, n = 1 CCW to rank - 1; r = rail), RC QPs set up as
//     sparknet's _roce_proxy.c does (GID by subnet, RESET->INIT->RTR->RTS, same timers);
//   * a proxy thread that posts host-queued descriptors as RDMA WRITEs (last WR per rail WRITE_WITH_IMM) once
//     their READY condition, slot serialization and bank credit hold, publishes rx_done / tx_done counters from
//     completions, and pushes consumed[] bank words to both neighbours' credit_from[] (inline writes);
//   * GPU-side waits and writes as stream mem-ops (cuStreamBatchMemOp WAIT_VALUE_32 GEQ / WRITE_VALUE_32), or a
//     one-thread kernel fallback (SPARK_ERGO_RDMA_WAIT_MODE=stream_memop|kernel, default: probe).
//
// Memory ordering on GB10 (aarch64 CPU, NIC DMA and GPU all coherent on pinned host memory):
//   GPU -> NIC  producer kernels; cuStreamWriteValue32 (default flags = system-scope fence before the store) of the
//               READY word; proxy __atomic acquire load sees it; dmb osh; ibv_post_send (libmlx5 issues dmb oshst
//               before the doorbell); the NIC DMA-reads the payload after the doorbell.
//   NIC -> GPU  RC places a QP's writes in order and raises the IMM completion after them (no relaxed ordering
//               requested); proxy polls the CQE (libmlx5 orders the CQE read); dmb osh; release store of rx_done;
//               cuStreamWaitValue32 GEQ (+FLUSH where supported) releases the stream; consumer kernels launch
//               after. The same NIC-writes-data, GPU-polls-word chain is what sparknet's oneshot path runs on
//               these machines.
//   NIC -> NIC  (AllGather relay) CQE seen, dmb osh, post on another HCA (doorbell barrier as above).
//   credits     consumer kernels done; WriteValue32 (fenced) of consumed[bank]; proxy acquire load; inline RDMA
//               write into the neighbour's credit_from[]; that proxy acquire-loads it before posting into the bank.
//   tx_done     send CQE = the NIC finished reading the source; dmb osh; release store; GPU may rewrite the rows.
//   kernel mode ld.acquire.sys spin / __threadfence_system + st.release.sys.
//
// Build (DGX Spark, CUDA 13.2):
//   nvcc -O3 -std=c++17 -arch=sm_121a -Xcompiler=-fPIC -shared spark_ergo/csrc/prefill_rdma_ring.cu \
//        -libverbs -lpthread -lcuda -o spark_ergo/csrc/libprefill_rdma_ring.so

#include <arpa/inet.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <errno.h>
#include <infiniband/verbs.h>
#include <pthread.h>
#include <sched.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/prctl.h>
#endif

// ABI shared with prefill_rdma_ring.py (tests/test_prefill_rdma_ring.py parses these lines).
#define RR_ABI 1
#define RR_NQ 4096
#define RR_N_READY 8192
#define RR_NSLOT 256
#define RR_NBANK 64
#define RR_READY_BASE 0
#define RR_RX_BASE 8192
#define RR_TX_BASE 8448
#define RR_CONSUMED_BASE 8704
#define RR_CREDIT_BASE 8768
#define RR_STATUS_BASE 8896
#define RR_CTRL_BYTES 65536
#define RR_MAX_WR 128
#define RR_RX_WIN 16

#define RR_PORT 1
#define RR_SQ_DEPTH 1024
#define RR_SQ_RESERVE 32  // send WRs kept free for credit writes
#define RR_RQ_DEPTH 1024
#define RR_RQ_BATCH 64
#define RR_SCAN 512       // pending descriptors examined per proxy pass (deadlock freedom needs 1)
#define RR_MEMOP_BATCH 256
#define RR_KERNEL_BATCH 32
#define RR_POISON 0x40000000u
#define RR_IDLE_SPIN_NS 20000000ull
#define RR_MAGIC 0x524e4752u
#define RR_CPU_MAX 1024
#define RR_IMM_USE_MASK 0x7FFFFFu

static_assert(RR_RX_BASE == RR_READY_BASE + RR_N_READY, "control layout");
static_assert(RR_TX_BASE == RR_RX_BASE + RR_NSLOT, "control layout");
static_assert(RR_CONSUMED_BASE == RR_TX_BASE + RR_NSLOT, "control layout");
static_assert(RR_CREDIT_BASE == RR_CONSUMED_BASE + RR_NBANK, "control layout");
static_assert(RR_STATUS_BASE == RR_CREDIT_BASE + 2 * RR_NBANK, "control layout");
static_assert((RR_STATUS_BASE + 64) * 4 <= RR_CTRL_BYTES, "control words fit before the data");
static_assert(RR_NSLOT <= 256, "slot id is the IMM's top byte");
static_assert((RR_RX_WIN & (RR_RX_WIN - 1)) == 0, "window is a power of two");
static_assert((1ull << 32) % RR_NQ == 0, "queue index wraps with u32");

#if defined(__aarch64__)
#define RR_DMB_OSH() __asm__ volatile("dmb osh" ::: "memory")
#else
#define RR_DMB_OSH() __atomic_thread_fence(__ATOMIC_SEQ_CST)
#endif

static inline uint32_t ld_acq(const uint32_t *p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
static inline void st_rel(uint32_t *p, uint32_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
static inline int cyc_ge(uint32_t a, uint32_t b) { return (int32_t)(a - b) >= 0; }
static inline uint64_t round_up64(uint64_t n, uint64_t m) { return (n + m - 1) / m * m; }

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

typedef struct {  // == prefill_rdma_ring._Desc
    uint64_t src_off, dst_off, nbytes;
    uint32_t ready_kind, ready_idx, ready_val, dir, slot, use, bank, need;
} rr_desc_t;
static_assert(sizeof(rr_desc_t) == 56, "descriptor layout");

typedef struct {
    uint32_t rkey, qpn, mtu, lid;
    uint8_t gid[16];
} rr_blob_ep_t;

typedef struct {
    uint32_t magic, abi, rank, world;
    uint64_t region_addr, region_bytes;
    rr_blob_ep_t ep[2][2];
} rr_blob_t;

typedef struct {
    char name[64];
    struct ibv_context *ctx;
    struct ibv_pd *pd;
    struct ibv_mr *mr;
    struct ibv_cq *cq;
    struct ibv_qp *qp;
    union ibv_gid gid;
    int gid_index;
    uint16_t lid;
    enum ibv_mtu mtu;
    uint64_t peer_addr;
    uint32_t peer_rkey;
    uint32_t inflight;  // send WRs posted and not yet retired by a signaled completion
    uint32_t rq_used;   // recv WQEs consumed and not yet reposted
    uint64_t bytes;
} rr_ep_t;

enum { ST_MSGS_POSTED, ST_MSGS_COMPLETED, ST_IMMS, ST_CREDITS, ST_BYTES, ST_WRS, ST_CPU, ST_STALL_CREDIT,
       ST_STALL_SQ, ST_WAIT_MODE, ST_N };

typedef struct {
    uint32_t rail, len;
    uint64_t off;
} rr_part_t;

typedef struct {
    uint32_t n;
    uint32_t idx[RR_KERNEL_BATCH];
    uint32_t val[RR_KERNEL_BATCH];
} rr_words_arg;

typedef struct rr_ctx {
    int dev, rank, world;
    uint8_t *region;
    uint32_t *ctrl;
    uint64_t region_bytes;
    CUdeviceptr dregion;
    uint32_t slice_bytes;
    uint64_t timeout_ns;
    int wait_mode;  // 0 stream mem-ops, 1 kernel
    unsigned wait_flags;
    rr_ep_t ep[2][2];
    // host -> proxy descriptor ring: the host writes head, the proxy tail
    rr_desc_t q[RR_NQ];
    uint8_t posted[RR_NQ];
    uint32_t head, tail;
    pthread_mutex_t post_mu, mu;
    pthread_cond_t cv;
    int sleeping;
    // proxy state
    uint32_t rx_done[RR_NSLOT], tx_done[RR_NSLOT], tx_use[RR_NSLOT];
    uint8_t tx_pending[RR_NSLOT];
    uint32_t rx_tag[RR_NSLOT][RR_RX_WIN];
    uint8_t rx_cnt[RR_NSLOT][RR_RX_WIN], rx_need[RR_NSLOT][RR_RX_WIN];
    uint32_t credit_sent[RR_NBANK];
    uint64_t last_progress_ns;
    uint64_t cpu_mask[RR_CPU_MAX / 64];
    int cpu_count;
    pthread_t thread;
    int running, failed, mutex_ready;
    uint64_t stat[ST_N];
    char err[512];
} rr_ctx;

static void set_err(rr_ctx *c, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(c->err, sizeof(c->err), fmt, ap);
    va_end(ap);
}

#define STAT_ADD(c, i, v) __atomic_fetch_add(&(c)->stat[i], (uint64_t)(v), __ATOMIC_RELAXED)

// Proxy-fatal: record why, then lift every rx/tx counter far ahead so no GPU stream stays blocked on this ring.
// The next Python call sees rr_failed() and raises (the data of the in-flight call is garbage by then).
static void rr_fail(rr_ctx *c, const char *fmt, ...) {
    if (__atomic_load_n(&c->failed, __ATOMIC_ACQUIRE)) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(c->err, sizeof(c->err), fmt, ap);
    va_end(ap);
    for (int s = 0; s < RR_NSLOT; s++) {
        st_rel(&c->ctrl[RR_RX_BASE + s], c->rx_done[s] + RR_POISON);
        st_rel(&c->ctrl[RR_TX_BASE + s], c->tx_done[s] + RR_POISON);
    }
    __atomic_store_n(&c->failed, 1, __ATOMIC_RELEASE);
}

// ------------------------------------------------------------------------------------------ GPU side

__global__ void rr_wait_kernel(const uint32_t *words, rr_words_arg a) {
    for (uint32_t i = 0; i < a.n; i++) {
        const uint32_t *p = words + a.idx[i];
        for (;;) {
            uint32_t v;
            asm volatile("ld.acquire.sys.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
            if ((int32_t)(v - a.val[i]) >= 0) break;
            __nanosleep(128);
        }
    }
}

__global__ void rr_write_kernel(uint32_t *words, rr_words_arg a) {
    __threadfence_system();
    for (uint32_t i = 0; i < a.n; i++)
        asm volatile("st.release.sys.u32 [%0], %1;" ::"l"(words + a.idx[i]), "r"(a.val[i]) : "memory");
}

static int probe_memops(rr_ctx *c) {
    cudaStream_t s;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    const uint32_t magic = 0x5A5A0001u;
    CUdeviceptr w = c->dregion + 4ull * RR_STATUS_BASE;
    int ok = cuStreamWriteValue32((CUstream)s, w, magic, CU_STREAM_WRITE_VALUE_DEFAULT) == CUDA_SUCCESS &&
             cuStreamWaitValue32((CUstream)s, w, magic, CU_STREAM_WAIT_VALUE_GEQ | c->wait_flags) == CUDA_SUCCESS &&
             cudaStreamSynchronize(s) == cudaSuccess && ld_acq(&c->ctrl[RR_STATUS_BASE]) == magic;
    cudaGetLastError();
    cudaStreamDestroy(s);
    st_rel(&c->ctrl[RR_STATUS_BASE], 0);
    return ok;
}

static int check_words(rr_ctx *c, int n, const uint32_t *idx) {
    if (n < 0) return set_err(c, "negative word count"), -1;
    for (int i = 0; i < n; i++)
        if (idx[i] >= RR_STATUS_BASE) return set_err(c, "control word %u out of range", idx[i]), -1;
    return 0;
}

static int memops(rr_ctx *c, CUstream stream, int n, const uint32_t *idx, const uint32_t *val, int wait) {
    CUstreamBatchMemOpParams p[RR_MEMOP_BATCH];
    for (int i0 = 0; i0 < n; i0 += RR_MEMOP_BATCH) {
        int m = n - i0 < RR_MEMOP_BATCH ? n - i0 : RR_MEMOP_BATCH;
        memset(p, 0, sizeof(p[0]) * (size_t)m);
        for (int i = 0; i < m; i++) {
            if (wait) {
                p[i].waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
                p[i].waitValue.address = c->dregion + 4ull * idx[i0 + i];
                p[i].waitValue.value = val[i0 + i];
                p[i].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ | c->wait_flags;
            } else {
                p[i].writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
                p[i].writeValue.address = c->dregion + 4ull * idx[i0 + i];
                p[i].writeValue.value = val[i0 + i];
                p[i].writeValue.flags = CU_STREAM_WRITE_VALUE_DEFAULT;  // fence before the store
            }
        }
        CUresult r = cuStreamBatchMemOp(stream, (unsigned)m, p, 0);
        if (r != CUDA_SUCCESS) {
            const char *msg = NULL;
            cuGetErrorString(r, &msg);
            return set_err(c, "cuStreamBatchMemOp(%s): %s", wait ? "wait" : "write", msg ? msg : "?"), -1;
        }
    }
    return 0;
}

static int kernels(rr_ctx *c, cudaStream_t stream, int n, const uint32_t *idx, const uint32_t *val, int wait) {
    for (int i0 = 0; i0 < n; i0 += RR_KERNEL_BATCH) {
        rr_words_arg a;
        a.n = (uint32_t)(n - i0 < RR_KERNEL_BATCH ? n - i0 : RR_KERNEL_BATCH);
        for (uint32_t i = 0; i < a.n; i++) {
            a.idx[i] = idx[i0 + i];
            a.val[i] = val[i0 + i];
        }
        if (wait)
            rr_wait_kernel<<<1, 1, 0, stream>>>((const uint32_t *)c->dregion, a);
        else
            rr_write_kernel<<<1, 1, 0, stream>>>((uint32_t *)c->dregion, a);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return set_err(c, "rr_%s_kernel: %s", wait ? "wait" : "write", cudaGetErrorString(e)), -1;
    }
    return 0;
}

// ------------------------------------------------------------------------------------------ verbs setup

// sparknet's select_gid_into: the one IPv4 RoCE v2 GID of port 1 inside network/prefix (prefix 0: any).
static int select_gid(rr_ctx *c, rr_ep_t *e, int slots, uint32_t network, int prefix) {
    uint32_t mask = prefix == 0 ? 0 : 0xffffffffu << (32 - prefix);
    static const uint8_t v4_mapped[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
    int count = 0;
    for (int i = 0; i < slots; i++) {
        struct ibv_gid_entry entry;
        int rc = ibv_query_gid_ex(e->ctx, RR_PORT, (uint32_t)i, &entry, 0);
        if (rc == ENODATA) continue;
        if (rc != 0) return set_err(c, "ibv_query_gid_ex(%s, %d): %s", e->name, i, strerror(rc)), -1;
        const uint8_t *raw = entry.gid.raw;
        if (entry.gid_type != IBV_GID_TYPE_ROCE_V2 || memcmp(raw, v4_mapped, sizeof(v4_mapped)) != 0) continue;
        uint32_t addr = (uint32_t)raw[12] << 24 | (uint32_t)raw[13] << 16 | (uint32_t)raw[14] << 8 | raw[15];
        if ((addr & mask) != (network & mask)) continue;
        if (count++ == 0) {
            e->gid = entry.gid;
            e->gid_index = i;
        }
    }
    if (count == 1) return 0;
    set_err(c, "RDMA device %s has %d IPv4 RoCE v2 GIDs in %u.%u.%u.%u/%d (need exactly one)", e->name, count,
            network >> 24, (network >> 16) & 255u, (network >> 8) & 255u, network & 255u, prefix);
    return -1;
}

static int post_recvs(rr_ctx *c, rr_ep_t *e, int n) {
    struct ibv_recv_wr wr[RR_RQ_BATCH], *bad = NULL;
    while (n > 0) {
        int m = n < RR_RQ_BATCH ? n : RR_RQ_BATCH;
        memset(wr, 0, sizeof(wr[0]) * (size_t)m);
        for (int i = 0; i < m; i++) wr[i].next = i + 1 < m ? &wr[i + 1] : NULL;  // zero-SGE: IMM only
        int rc = ibv_post_recv(e->qp, wr, &bad);
        if (rc != 0) return set_err(c, "ibv_post_recv(%s): %s", e->name, strerror(rc)), -1;
        n -= m;
    }
    return 0;
}

static int open_ep(rr_ctx *c, rr_ep_t *e, const char *name, uint32_t network, int prefix) {
    snprintf(e->name, sizeof(e->name), "%s", name);
    int num = 0;
    struct ibv_device **list = ibv_get_device_list(&num);
    if (list == NULL) return set_err(c, "ibv_get_device_list: %s", strerror(errno)), -1;
    struct ibv_device *dev = NULL;
    for (int i = 0; i < num; i++)
        if (strcmp(ibv_get_device_name(list[i]), name) == 0) dev = list[i];
    if (dev != NULL) e->ctx = ibv_open_device(dev);
    ibv_free_device_list(list);
    if (dev == NULL) return set_err(c, "RDMA device %s not found", name), -1;
    if (e->ctx == NULL) return set_err(c, "ibv_open_device(%s): %s", name, strerror(errno)), -1;
    struct ibv_port_attr port;
    if (ibv_query_port(e->ctx, RR_PORT, &port) != 0) return set_err(c, "ibv_query_port(%s)", name), -1;
    if (port.state != IBV_PORT_ACTIVE) return set_err(c, "RDMA device %s port %d is not active", name, RR_PORT), -1;
    e->lid = port.lid;
    e->mtu = port.active_mtu;
    if (select_gid(c, e, port.gid_tbl_len, network, prefix) != 0) return -1;
    e->pd = ibv_alloc_pd(e->ctx);
    if (e->pd == NULL) return set_err(c, "ibv_alloc_pd(%s): %s", name, strerror(errno)), -1;
    e->mr = ibv_reg_mr(e->pd, c->region, c->region_bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    if (e->mr == NULL) return set_err(c, "ibv_reg_mr(%s, %llu B UMA region): %s", name,
                                      (unsigned long long)c->region_bytes, strerror(errno)), -1;
    e->cq = ibv_create_cq(e->ctx, RR_SQ_DEPTH + RR_RQ_DEPTH + 64, NULL, NULL, 0);
    if (e->cq == NULL) return set_err(c, "ibv_create_cq(%s): %s", name, strerror(errno)), -1;
    struct ibv_qp_init_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.send_cq = e->cq;
    attr.recv_cq = e->cq;
    attr.qp_type = IBV_QPT_RC;
    attr.cap.max_send_wr = RR_SQ_DEPTH;
    attr.cap.max_recv_wr = RR_RQ_DEPTH;
    attr.cap.max_send_sge = 1;
    attr.cap.max_recv_sge = 1;
    attr.cap.max_inline_data = 16;
    e->qp = ibv_create_qp(e->pd, &attr);
    if (e->qp == NULL) return set_err(c, "ibv_create_qp(%s): %s", name, strerror(errno)), -1;
    struct ibv_qp_attr init;
    memset(&init, 0, sizeof(init));
    init.qp_state = IBV_QPS_INIT;
    init.pkey_index = 0;
    init.port_num = RR_PORT;
    init.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
    int rc = ibv_modify_qp(e->qp, &init, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
    if (rc != 0) return set_err(c, "ibv_modify_qp(%s, INIT): %s", name, strerror(rc)), -1;
    return post_recvs(c, e, RR_RQ_DEPTH);
}

static int connect_ep(rr_ctx *c, rr_ep_t *e, const rr_blob_ep_t *pe) {
    struct ibv_qp_attr rtr;
    memset(&rtr, 0, sizeof(rtr));
    rtr.qp_state = IBV_QPS_RTR;
    rtr.path_mtu = (enum ibv_mtu)(pe->mtu < (uint32_t)e->mtu ? pe->mtu : (uint32_t)e->mtu);
    rtr.dest_qp_num = pe->qpn;
    rtr.rq_psn = 0;
    rtr.max_dest_rd_atomic = 1;
    rtr.min_rnr_timer = 12;
    rtr.ah_attr.is_global = 1;
    rtr.ah_attr.dlid = (uint16_t)pe->lid;
    rtr.ah_attr.port_num = RR_PORT;
    memcpy(rtr.ah_attr.grh.dgid.raw, pe->gid, 16);
    rtr.ah_attr.grh.sgid_index = (uint8_t)e->gid_index;
    rtr.ah_attr.grh.hop_limit = 64;
    int rc = ibv_modify_qp(e->qp, &rtr, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                                            IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
    if (rc != 0) return set_err(c, "ibv_modify_qp(%s, RTR): %s", e->name, strerror(rc)), -1;
    struct ibv_qp_attr rts;
    memset(&rts, 0, sizeof(rts));
    rts.qp_state = IBV_QPS_RTS;
    rts.timeout = 14;
    rts.retry_cnt = 7;
    rts.rnr_retry = 7;
    rts.sq_psn = 0;
    rts.max_rd_atomic = 1;
    rc = ibv_modify_qp(e->qp, &rts, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                                        IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC);
    if (rc != 0) return set_err(c, "ibv_modify_qp(%s, RTS): %s", e->name, strerror(rc)), -1;
    return 0;
}

// ------------------------------------------------------------------------------------------ proxy CPU

#ifdef __linux__
static void mask_set(uint64_t *m, long cpu) { m[cpu / 64] |= 1ull << (cpu % 64); }

static long cpu_score(long cpu) {
    const char *fmt[2] = {"/sys/devices/system/cpu/cpu%ld/cpufreq/cpuinfo_max_freq",
                          "/sys/devices/system/cpu/cpu%ld/cpu_capacity"};
    for (int i = 0; i < 2; i++) {
        char path[128];
        snprintf(path, sizeof(path), fmt[i], cpu);
        FILE *f = fopen(path, "r");
        long v = -1;
        if (f != NULL) {
            if (fscanf(f, "%ld", &v) != 1) v = -1;
            fclose(f);
        }
        if (v > 0) return v;
    }
    return -1;
}
#endif

// SPARK_ERGO_RDMA_PROXY_CPU: none (default) | CPU list "18" / "15-19" | big (performance cores in the affinity
// mask) | fast (the second-highest performance core: sparknet's decode proxy takes the highest with "fast").
static int resolve_cpus(rr_ctx *c, const char *v) {
    memset(c->cpu_mask, 0, sizeof(c->cpu_mask));
    c->cpu_count = 0;
    if (v == NULL || !*v || strcmp(v, "none") == 0) return 0;
#ifdef __linux__
    long ncpu = sysconf(_SC_NPROCESSORS_CONF);
    if (ncpu > RR_CPU_MAX) ncpu = RR_CPU_MAX;
    if (strcmp(v, "big") == 0 || strcmp(v, "fast") == 0) {
        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0)
            for (long i = 0; i < ncpu; i++) CPU_SET(i, &allowed);
        long best = -1, worst = -1, fast[2] = {-1, -1};
        for (long i = 0; i < ncpu; i++) {
            long s = cpu_score(i);
            if (s < 0) continue;
            if (s > best) best = s;
            if (worst < 0 || s < worst) worst = s;
        }
        if (best < 0) return set_err(c, "SPARK_ERGO_RDMA_PROXY_CPU=%s: no cpufreq/cpu_capacity in sysfs", v), -1;
        for (long i = 0; i < ncpu; i++) {
            long s = cpu_score(i);
            if (!CPU_ISSET(i, &allowed) || s < 0 || (best != worst && s <= (best + worst) / 2)) continue;
            mask_set(c->cpu_mask, i);
            c->cpu_count++;
            fast[1] = fast[0];
            fast[0] = i;
        }
        if (c->cpu_count == 0) return set_err(c, "SPARK_ERGO_RDMA_PROXY_CPU=%s: no allowed performance core", v), -1;
        if (strcmp(v, "fast") == 0) {
            memset(c->cpu_mask, 0, sizeof(c->cpu_mask));
            mask_set(c->cpu_mask, fast[1] >= 0 ? fast[1] : fast[0]);
            c->cpu_count = 1;
        }
        return 0;
    }
    for (const char *p = v; *p;) {
        char *end = NULL;
        long a = strtol(p, &end, 10), b;
        if (end == p || a < 0 || a >= ncpu) break;
        b = a;
        p = end;
        if (*p == '-') {
            b = strtol(p + 1, &end, 10);
            if (end == p + 1 || b < a || b >= ncpu) break;
            p = end;
        }
        for (long i = a; i <= b; i++) mask_set(c->cpu_mask, i), c->cpu_count++;
        if (*p == ',') p++;
        else if (*p) break;
        if (!*p) return 0;
    }
    return set_err(c, "SPARK_ERGO_RDMA_PROXY_CPU must be none, big, fast or a CPU list below %ld", ncpu), -1;
#else
    return set_err(c, "SPARK_ERGO_RDMA_PROXY_CPU needs Linux"), -1;
#endif
}

static void place_thread(rr_ctx *c) {
#ifdef __linux__
    pthread_setname_np(pthread_self(), "rdma-ring-proxy");
    prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0);
    if (c->cpu_count > 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        for (long i = 0; i < RR_CPU_MAX; i++)
            if ((c->cpu_mask[i / 64] >> (i % 64)) & 1) CPU_SET(i, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
    int cpu = sched_getcpu();
    __atomic_store_n(&c->stat[ST_CPU], (uint64_t)(cpu >= 0 ? cpu + 1 : 0), __ATOMIC_RELAXED);
#else
    (void)c;
#endif
}

// ------------------------------------------------------------------------------------------ proxy

// prefill_rdma_ring.rail_split: rail 0 the first half (64-aligned), rail 1 the rest, <= RR_MAX_WR WRs per rail.
static int rail_parts(uint64_t nbytes, uint32_t slice, rr_part_t *out) {
    if (nbytes == 0) {
        out[0].rail = 0, out[0].off = 0, out[0].len = 0;
        return 1;
    }
    uint64_t half0 = round_up64(nbytes / 2, 64);
    if (half0 > nbytes) half0 = nbytes;
    int n = 0;
    for (uint32_t rail = 0; rail < 2; rail++) {
        uint64_t off = rail ? half0 : 0, len = rail ? nbytes - half0 : half0;
        if (!len) continue;
        uint64_t need = (len + RR_MAX_WR - 1) / RR_MAX_WR;
        uint64_t step = round_up64(need > slice ? need : slice, 64);
        for (uint64_t o = 0; o < len; o += step) {
            out[n].rail = rail;
            out[n].off = off + o;
            out[n].len = (uint32_t)(len - o < step ? len - o : step);
            n++;
        }
    }
    return n;
}

static int post_msg(rr_ctx *c, const rr_desc_t *d, const rr_part_t *parts, int np) {
    int rails = (int)parts[np - 1].rail + 1;
    uint32_t imm = htonl(d->slot << 24 | (uint32_t)(rails - 1) << 23 | (d->use & RR_IMM_USE_MASK));
    struct ibv_send_wr wr[RR_MAX_WR], *bad = NULL;
    struct ibv_sge sge[RR_MAX_WR];
    for (int rail = 0, i = 0; rail < rails; rail++) {
        rr_ep_t *e = &c->ep[d->dir][rail];
        int k = 0;
        uint64_t bytes = 0;
        for (; i < np && (int)parts[i].rail == rail; i++, k++) {
            memset(&wr[k], 0, sizeof(wr[k]));
            sge[k].addr = (uintptr_t)(c->region + d->src_off + parts[i].off);
            sge[k].length = parts[i].len;
            sge[k].lkey = e->mr->lkey;
            wr[k].sg_list = parts[i].len ? &sge[k] : NULL;
            wr[k].num_sge = parts[i].len ? 1 : 0;
            wr[k].opcode = IBV_WR_RDMA_WRITE;
            wr[k].wr.rdma.remote_addr = e->peer_addr + d->dst_off + parts[i].off;
            wr[k].wr.rdma.rkey = e->peer_rkey;
            wr[k].next = &wr[k + 1];
            bytes += parts[i].len;
        }
        wr[k - 1].next = NULL;
        wr[k - 1].opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        wr[k - 1].imm_data = imm;
        wr[k - 1].send_flags = IBV_SEND_SIGNALED;
        wr[k - 1].wr_id = 1ull << 62 | (uint64_t)k << 32 | d->slot;
        int rc = ibv_post_send(e->qp, wr, &bad);
        if (rc != 0) return rr_fail(c, "ibv_post_send(%s, slot %u use %u): %s", e->name, d->slot, d->use, strerror(rc)), -1;
        e->inflight += (uint32_t)k;
        __atomic_fetch_add(&e->bytes, bytes, __ATOMIC_RELAXED);
        STAT_ADD(c, ST_WRS, k);
    }
    c->tx_pending[d->slot] = (uint8_t)rails;
    c->tx_use[d->slot] = d->use;
    STAT_ADD(c, ST_MSGS_POSTED, 1);
    STAT_ADD(c, ST_BYTES, d->nbytes);
    return 0;
}

static int on_imm(rr_ctx *c, uint32_t imm) {
    uint32_t s = imm >> 24, n_imm = ((imm >> 23) & 1) + 1;
    uint32_t next = c->rx_done[s] + 1;
    uint32_t delta = ((imm & RR_IMM_USE_MASK) - next) & RR_IMM_USE_MASK;
    if (delta >= RR_RX_WIN)
        return rr_fail(c, "slot %u: IMM for use %u while use %u is next (window %d)", s, next + delta, next,
                       RR_RX_WIN), -1;
    uint32_t u = next + delta, w = u & (RR_RX_WIN - 1);
    if (c->rx_tag[s][w] != u) {
        if (c->rx_cnt[s][w]) return rr_fail(c, "slot %u: use %u collides with pending use %u", s, u, c->rx_tag[s][w]), -1;
        c->rx_tag[s][w] = u;
        c->rx_need[s][w] = (uint8_t)n_imm;
    } else if (c->rx_need[s][w] != n_imm || c->rx_cnt[s][w] >= n_imm) {
        return rr_fail(c, "slot %u use %u: inconsistent IMMs", s, u), -1;
    }
    c->rx_cnt[s][w]++;
    STAT_ADD(c, ST_IMMS, 1);
    uint32_t d = c->rx_done[s];
    for (;;) {
        uint32_t f = (d + 1) & (RR_RX_WIN - 1);
        if (c->rx_tag[s][f] != d + 1 || c->rx_cnt[s][f] < c->rx_need[s][f]) break;
        c->rx_cnt[s][f] = 0;
        d++;
    }
    if (d != c->rx_done[s]) {
        c->rx_done[s] = d;
        st_rel(&c->ctrl[RR_RX_BASE + s], d);  // after the dmb osh that followed the CQ poll
    }
    return 0;
}

static void on_send(rr_ctx *c, rr_ep_t *e, uint64_t wr_id) {
    e->inflight -= (uint32_t)((wr_id >> 32) & 0xFFFF);
    if (wr_id >> 62 != 1) return;
    uint32_t s = (uint32_t)(wr_id & 0xFF);
    if (--c->tx_pending[s] == 0) {
        c->tx_done[s] = c->tx_use[s];
        st_rel(&c->ctrl[RR_TX_BASE + s], c->tx_done[s]);
        STAT_ADD(c, ST_MSGS_COMPLETED, 1);
    }
}

static int poll_ep(rr_ctx *c, rr_ep_t *e) {
    struct ibv_wc wc[64];
    int total = 0;
    for (int round = 0; round < 8; round++) {
        int k = ibv_poll_cq(e->cq, 64, wc);
        if (k < 0) return rr_fail(c, "ibv_poll_cq(%s) failed", e->name), -1;
        if (k == 0) break;
        RR_DMB_OSH();  // CQEs (and the NIC writes they follow) before every store published below
        for (int i = 0; i < k; i++) {
            if (wc[i].status != IBV_WC_SUCCESS)
                return rr_fail(c, "%s %s completion: %s (vendor_err 0x%x, wr_id 0x%llx)", e->name,
                               (wc[i].opcode & IBV_WC_RECV) ? "recv" : "send", ibv_wc_status_str(wc[i].status),
                               wc[i].vendor_err, (unsigned long long)wc[i].wr_id), -1;
            if (wc[i].opcode == IBV_WC_RECV_RDMA_WITH_IMM) {
                if (on_imm(c, ntohl(wc[i].imm_data)) != 0) return -1;
                e->rq_used++;
            } else if (!(wc[i].opcode & IBV_WC_RECV)) {
                on_send(c, e, wc[i].wr_id);
            }
        }
        total += k;
        if (k < 64) break;
    }
    if (e->rq_used >= RR_RQ_BATCH) {
        if (post_recvs(c, e, (int)e->rq_used) != 0) {
            char why[sizeof(c->err)];
            snprintf(why, sizeof(why), "%s", c->err);
            return rr_fail(c, "%s", why), -1;
        }
        e->rq_used = 0;
    }
    return total;
}

static int push_credits(rr_ctx *c) {
    int k = 0;
    for (int b = 0; b < RR_NBANK; b++) {
        uint32_t v = ld_acq(&c->ctrl[RR_CONSUMED_BASE + b]);
        if (v == c->credit_sent[b]) continue;
        if (c->ep[0][0].inflight >= RR_SQ_DEPTH || c->ep[1][0].inflight >= RR_SQ_DEPTH) break;
        RR_DMB_OSH();
        for (int n = 0; n < 2; n++) {  // my CW neighbour holds me as its CCW peer, and vice versa
            rr_ep_t *e = &c->ep[n][0];
            uint32_t val = v;
            struct ibv_sge sge;
            sge.addr = (uintptr_t)&val;
            sge.length = 4;
            sge.lkey = e->mr->lkey;
            struct ibv_send_wr wr, *bad = NULL;
            memset(&wr, 0, sizeof(wr));
            wr.wr_id = 2ull << 62 | 1ull << 32;
            wr.sg_list = &sge;
            wr.num_sge = 1;
            wr.opcode = IBV_WR_RDMA_WRITE;
            wr.send_flags = IBV_SEND_INLINE | IBV_SEND_SIGNALED;
            wr.wr.rdma.remote_addr = e->peer_addr + 4ull * (RR_CREDIT_BASE + (1 - n) * RR_NBANK + b);
            wr.wr.rdma.rkey = e->peer_rkey;
            int rc = ibv_post_send(e->qp, &wr, &bad);
            if (rc != 0) return rr_fail(c, "ibv_post_send(%s, credit): %s", e->name, strerror(rc)), -1;
            e->inflight++;
        }
        c->credit_sent[b] = v;
        STAT_ADD(c, ST_CREDITS, 1);
        k++;
    }
    return k;
}

static int post_descs(rr_ctx *c) {
    uint32_t head = ld_acq(&c->head), tail = c->tail;
    int posted = 0;
    rr_part_t parts[2 * RR_MAX_WR];
    for (uint32_t i = tail; i != head && i - tail < RR_SCAN; i++) {
        uint32_t qi = i % RR_NQ;
        if (c->posted[qi]) continue;
        const rr_desc_t *d = &c->q[qi];
        if (!cyc_ge(c->tx_done[d->slot], d->use - 1)) continue;  // the slot's previous use is still in flight
        uint32_t ready = d->ready_kind == 0 ? ld_acq(&c->ctrl[d->ready_idx]) : c->rx_done[d->ready_idx];
        if (!cyc_ge(ready, d->ready_val)) continue;
        if (!cyc_ge(ld_acq(&c->ctrl[RR_CREDIT_BASE + d->dir * RR_NBANK + d->bank]), d->need)) {
            STAT_ADD(c, ST_STALL_CREDIT, 1);
            continue;
        }
        int np = rail_parts(d->nbytes, c->slice_bytes, parts);
        uint32_t per_rail[2] = {0, 0};
        for (int p = 0; p < np; p++) per_rail[parts[p].rail]++;
        if (c->ep[d->dir][0].inflight + per_rail[0] > RR_SQ_DEPTH - RR_SQ_RESERVE ||
            c->ep[d->dir][1].inflight + per_rail[1] > RR_SQ_DEPTH - RR_SQ_RESERVE) {
            STAT_ADD(c, ST_STALL_SQ, 1);
            continue;
        }
        RR_DMB_OSH();  // READY / credit observations before the payload DMA the doorbell starts
        if (post_msg(c, d, parts, np) != 0) return -1;
        c->posted[qi] = 1;
        posted++;
    }
    uint32_t t = tail;
    while (t != head && c->posted[t % RR_NQ]) c->posted[t++ % RR_NQ] = 0;
    if (t != tail) st_rel(&c->tail, t);
    return posted;
}

static void diagnose_stall(rr_ctx *c) {
    uint32_t head = ld_acq(&c->head);
    for (uint32_t i = c->tail; i != head; i++) {
        const rr_desc_t *d = &c->q[i % RR_NQ];
        if (c->posted[i % RR_NQ]) continue;
        uint32_t ready = d->ready_kind == 0 ? ld_acq(&c->ctrl[d->ready_idx]) : c->rx_done[d->ready_idx];
        rr_fail(c, "prefill RDMA ring stalled %llu ms: oldest descriptor dir %u slot %u use %u: tx_done %u, "
                   "%s[%u] = %u (need %u), credit[%u][%u] = %u (need %u), %u pending",
                (unsigned long long)(c->timeout_ns / 1000000), d->dir, d->slot, d->use, c->tx_done[d->slot],
                d->ready_kind == 0 ? "ready" : "rx_done", d->ready_idx, ready, d->ready_val, d->dir, d->bank,
                ld_acq(&c->ctrl[RR_CREDIT_BASE + d->dir * RR_NBANK + d->bank]), d->need, head - c->tail);
        return;
    }
    rr_fail(c, "prefill RDMA ring stalled: sends outstanding cw %u/%u ccw %u/%u", c->ep[0][0].inflight,
            c->ep[0][1].inflight, c->ep[1][0].inflight, c->ep[1][1].inflight);
}

static void sleep_idle(rr_ctx *c) {
    pthread_mutex_lock(&c->mu);
    __atomic_store_n(&c->sleeping, 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&c->head, __ATOMIC_SEQ_CST) == c->tail && __atomic_load_n(&c->running, __ATOMIC_ACQUIRE)) {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        ts.tv_nsec += 1000000;
        if (ts.tv_nsec >= 1000000000) ts.tv_sec++, ts.tv_nsec -= 1000000000;
        pthread_cond_timedwait(&c->cv, &c->mu, &ts);
    }
    __atomic_store_n(&c->sleeping, 0, __ATOMIC_SEQ_CST);
    pthread_mutex_unlock(&c->mu);
}

// Spin while descriptors or sends are pending (prefill); after RR_IDLE_SPIN_NS without work, sleep in 1 ms
// condvar waits that rr_post cuts short (decode: one wakeup per ms, no core held).
static void *proxy_main(void *arg) {
    rr_ctx *c = (rr_ctx *)arg;
    place_thread(c);
    uint64_t idle_since = now_ns();
    c->last_progress_ns = idle_since;
    while (__atomic_load_n(&c->running, __ATOMIC_ACQUIRE)) {
        int work = 0;
        for (int n = 0; n < 2; n++)
            for (int r = 0; r < 2; r++) {
                int k = poll_ep(c, &c->ep[n][r]);
                if (k < 0) return NULL;
                work += k;
            }
        int k = push_credits(c);
        if (k < 0) return NULL;
        work += k;
        if ((k = post_descs(c)) < 0) return NULL;
        work += k;
        uint64_t t = now_ns();
        if (work) {
            c->last_progress_ns = idle_since = t;
            continue;
        }
        int pending = ld_acq(&c->head) != c->tail;
        for (int n = 0; n < 2; n++)
            for (int r = 0; r < 2; r++) pending |= c->ep[n][r].inflight != 0;
        if (pending) {
            if (t - c->last_progress_ns > c->timeout_ns) {
                diagnose_stall(c);
                return NULL;
            }
            idle_since = t;
        } else {
            c->last_progress_ns = t;
            if (t - idle_since > RR_IDLE_SPIN_NS) {
                sleep_idle(c);
            }
        }
    }
    return NULL;
}

// ------------------------------------------------------------------------------------------ C API

extern "C" {

void rr_destroy(void *ctx);

int rr_abi(void) { return RR_ABI; }

int rr_ctrl_layout(uint64_t *out, int n) {
    const uint64_t v[10] = {RR_NQ, RR_N_READY, RR_NSLOT, RR_NBANK, RR_READY_BASE,
                            RR_RX_BASE, RR_TX_BASE, RR_CONSUMED_BASE, RR_CREDIT_BASE, RR_CTRL_BYTES};
    for (int i = 0; i < n && i < 10; i++) out[i] = v[i];
    return 10;
}

uint64_t rr_blob_bytes(void) { return sizeof(rr_blob_t); }

void *rr_create(int dev, int rank, int world, const char **names, const uint32_t *net, const int *prefix,
                uint64_t region_bytes, uint32_t slice_bytes, uint32_t timeout_ms, char *err, int errlen) {
    rr_ctx *c = (rr_ctx *)calloc(1, sizeof(rr_ctx));
    if (c == NULL) {
        snprintf(err, (size_t)errlen, "out of memory");
        return NULL;
    }
    c->dev = dev, c->rank = rank, c->world = world;
    c->slice_bytes = (uint32_t)round_up64(slice_bytes < 4096 ? 4096 : slice_bytes, 64);
    c->timeout_ns = (uint64_t)(timeout_ms ? timeout_ms : 30000) * 1000000ull;
    pthread_condattr_t ca;
    pthread_condattr_init(&ca);
#ifdef __linux__
    pthread_condattr_setclock(&ca, CLOCK_MONOTONIC);
#endif
    pthread_mutex_init(&c->post_mu, NULL);
    pthread_mutex_init(&c->mu, NULL);
    pthread_cond_init(&c->cv, &ca);
    pthread_condattr_destroy(&ca);
    c->mutex_ready = 1;
    void *host = NULL, *dptr = NULL;
    const char *mode = getenv("SPARK_ERGO_RDMA_WAIT_MODE");
    CUdevice cudev;
    int flush = 0;
    if ((world != 1 && world != 4) || rank < 0 || rank >= world) {
        set_err(c, "rr_create: world %d rank %d (ring4 or a 1-rank loopback)", world, rank);
        goto fail;
    }
    if (region_bytes <= RR_CTRL_BYTES || region_bytes % 4096) {
        set_err(c, "rr_create: region of %llu B", (unsigned long long)region_bytes);
        goto fail;
    }
    if (cudaSetDevice(dev) != cudaSuccess || cudaFree(0) != cudaSuccess) {
        set_err(c, "cudaSetDevice(%d): %s", dev, cudaGetErrorString(cudaGetLastError()));
        goto fail;
    }
    if (cudaHostAlloc(&host, region_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        set_err(c, "cudaHostAlloc(%llu B, mapped): %s", (unsigned long long)region_bytes,
                cudaGetErrorString(cudaGetLastError()));
        goto fail;
    }
    c->region = (uint8_t *)host;
    c->ctrl = (uint32_t *)host;
    c->region_bytes = region_bytes;
    memset(host, 0, region_bytes);
    if (cudaHostGetDevicePointer(&dptr, host, 0) != cudaSuccess) {
        set_err(c, "cudaHostGetDevicePointer: %s", cudaGetErrorString(cudaGetLastError()));
        goto fail;
    }
    c->dregion = (CUdeviceptr)(uintptr_t)dptr;
    if (cuDeviceGet(&cudev, dev) == CUDA_SUCCESS &&
        cuDeviceGetAttribute(&flush, CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES, cudev) == CUDA_SUCCESS && flush)
        c->wait_flags = CU_STREAM_WAIT_VALUE_FLUSH;
    c->wait_mode = 1;
    if (mode == NULL || strcmp(mode, "kernel") != 0) {
        int ok = probe_memops(c);
        if (!ok && c->wait_flags) {  // FLUSH advertised but refused on host memory: plain GEQ waits
            c->wait_flags = 0;
            ok = probe_memops(c);
        }
        if (ok) {
            c->wait_mode = 0;
        } else if (mode != NULL && strcmp(mode, "stream_memop") == 0) {
            set_err(c, "SPARK_ERGO_RDMA_WAIT_MODE=stream_memop but the stream mem-op probe failed");
            goto fail;
        }
    }
    for (int n = 0; n < 2; n++)
        for (int r = 0; r < 2; r++)
            if (open_ep(c, &c->ep[n][r], names[2 * n + r], net[2 * n + r], prefix[2 * n + r]) != 0) goto fail;
    if (resolve_cpus(c, getenv("SPARK_ERGO_RDMA_PROXY_CPU")) != 0) goto fail;
    return c;
fail:
    snprintf(err, (size_t)errlen, "%s", c->err);
    rr_destroy(c);
    return NULL;
}

int rr_local_blob(void *ctx, char *out, uint64_t len) {
    rr_ctx *c = (rr_ctx *)ctx;
    if (len < sizeof(rr_blob_t)) return -1;
    rr_blob_t b;
    memset(&b, 0, sizeof(b));
    b.magic = RR_MAGIC, b.abi = RR_ABI, b.rank = (uint32_t)c->rank, b.world = (uint32_t)c->world;
    b.region_addr = (uint64_t)(uintptr_t)c->region;
    b.region_bytes = c->region_bytes;
    for (int n = 0; n < 2; n++)
        for (int r = 0; r < 2; r++) {
            rr_ep_t *e = &c->ep[n][r];
            b.ep[n][r].rkey = e->mr->rkey;
            b.ep[n][r].qpn = e->qp->qp_num;
            b.ep[n][r].mtu = (uint32_t)e->mtu;
            b.ep[n][r].lid = e->lid;
            memcpy(b.ep[n][r].gid, e->gid.raw, 16);
        }
    memcpy(out, &b, sizeof(b));
    return 0;
}

// blob_cw from rank + 1, blob_ccw from rank - 1 (both mine in a 1-rank loopback). My ep[n][r] pairs with the
// peer's ep[1 - n][r]: the same cable / rail seen from its other end.
int rr_connect(void *ctx, const char *blob_cw, const char *blob_ccw, uint64_t len) {
    rr_ctx *c = (rr_ctx *)ctx;
    if (len < sizeof(rr_blob_t)) return set_err(c, "peer blob of %llu B", (unsigned long long)len), -1;
    const char *raw[2] = {blob_cw, blob_ccw};
    for (int n = 0; n < 2; n++) {
        rr_blob_t b;
        memcpy(&b, raw[n], sizeof(b));
        uint32_t want = (uint32_t)((c->rank + (n == 0 ? 1 : c->world - 1)) % c->world);
        if (b.magic != RR_MAGIC || b.abi != RR_ABI || b.world != (uint32_t)c->world || b.rank != want ||
            b.region_bytes != c->region_bytes)
            return set_err(c, "%s neighbour blob does not match (rank %u, abi %u, region %llu B)", n ? "ccw" : "cw",
                           b.rank, b.abi, (unsigned long long)b.region_bytes), -1;
        for (int r = 0; r < 2; r++) {
            rr_ep_t *e = &c->ep[n][r];
            e->peer_addr = b.region_addr;
            e->peer_rkey = b.ep[1 - n][r].rkey;
            if (connect_ep(c, e, &b.ep[1 - n][r]) != 0) return -1;
        }
    }
    return 0;
}

int rr_start(void *ctx) {
    rr_ctx *c = (rr_ctx *)ctx;
    if (__atomic_load_n(&c->running, __ATOMIC_ACQUIRE)) return 0;
    __atomic_store_n(&c->running, 1, __ATOMIC_RELEASE);
    int rc = pthread_create(&c->thread, NULL, proxy_main, c);
    if (rc != 0) {
        __atomic_store_n(&c->running, 0, __ATOMIC_RELEASE);
        return set_err(c, "pthread_create: %s", strerror(rc)), -1;
    }
    return 0;
}

int rr_post(void *ctx, const rr_desc_t *d, int n) {
    rr_ctx *c = (rr_ctx *)ctx;
    if (__atomic_load_n(&c->failed, __ATOMIC_ACQUIRE)) return -1;
    for (int i = 0; i < n; i++) {
        const rr_desc_t *x = &d[i];
        int ok = x->dir < 2 && x->slot < RR_NSLOT && x->bank < RR_NBANK &&
                 (x->ready_kind == 0 ? x->ready_idx >= RR_READY_BASE && x->ready_idx < RR_READY_BASE + RR_N_READY
                                     : x->ready_kind == 1 && x->ready_idx < RR_NSLOT) &&
                 x->src_off >= RR_CTRL_BYTES && x->dst_off >= RR_CTRL_BYTES && x->nbytes <= c->region_bytes &&
                 x->src_off <= c->region_bytes - x->nbytes && x->dst_off <= c->region_bytes - x->nbytes;
        if (!ok) return set_err(c, "rr_post: invalid descriptor %d (slot %u, src %llu, dst %llu, %llu B)", i, x->slot,
                                (unsigned long long)x->src_off, (unsigned long long)x->dst_off,
                                (unsigned long long)x->nbytes), -1;
    }
    pthread_mutex_lock(&c->post_mu);
    uint64_t t0 = now_ns();
    for (int i = 0; i < n; i++) {
        while (c->head - ld_acq(&c->tail) >= RR_NQ) {  // full: the proxy frees entries as it posts them
            if (__atomic_load_n(&c->failed, __ATOMIC_ACQUIRE) || now_ns() - t0 > c->timeout_ns) {
                pthread_mutex_unlock(&c->post_mu);
                if (!__atomic_load_n(&c->failed, __ATOMIC_ACQUIRE)) set_err(c, "rr_post: descriptor ring full");
                return -1;
            }
            sched_yield();
        }
        c->q[c->head % RR_NQ] = d[i];
        __atomic_store_n(&c->head, c->head + 1, __ATOMIC_SEQ_CST);
    }
    pthread_mutex_unlock(&c->post_mu);
    if (__atomic_load_n(&c->sleeping, __ATOMIC_SEQ_CST)) {
        pthread_mutex_lock(&c->mu);
        pthread_cond_signal(&c->cv);
        pthread_mutex_unlock(&c->mu);
    }
    return 0;
}

int rr_wait(void *ctx, void *stream, int n, const uint32_t *idx, const uint32_t *val) {
    rr_ctx *c = (rr_ctx *)ctx;
    if (check_words(c, n, idx) != 0) return -1;
    return c->wait_mode == 0 ? memops(c, (CUstream)stream, n, idx, val, 1)
                             : kernels(c, (cudaStream_t)stream, n, idx, val, 1);
}

int rr_write(void *ctx, void *stream, int n, const uint32_t *idx, const uint32_t *val) {
    rr_ctx *c = (rr_ctx *)ctx;
    if (check_words(c, n, idx) != 0) return -1;
    return c->wait_mode == 0 ? memops(c, (CUstream)stream, n, idx, val, 0)
                             : kernels(c, (cudaStream_t)stream, n, idx, val, 0);
}

int rr_memcpy(void *dst, uint64_t dst_bytes, const void *src, uint64_t src_bytes, void *stream) {
    size_t n = (size_t)(dst_bytes < src_bytes ? dst_bytes : src_bytes);
    return cudaMemcpyAsync(dst, src, n, cudaMemcpyDefault, (cudaStream_t)stream) == cudaSuccess ? 0 : -1;
}

uint64_t rr_region(void *ctx) { return (uint64_t)(uintptr_t)((rr_ctx *)ctx)->region; }
uint64_t rr_device_region(void *ctx) { return (uint64_t)((rr_ctx *)ctx)->dregion; }
uint64_t rr_region_bytes(void *ctx) { return ((rr_ctx *)ctx)->region_bytes; }
int rr_failed(void *ctx) { return __atomic_load_n(&((rr_ctx *)ctx)->failed, __ATOMIC_ACQUIRE); }
const char *rr_error(void *ctx) { return ((rr_ctx *)ctx)->err; }
int rr_wait_mode(void *ctx) { return ((rr_ctx *)ctx)->wait_mode; }

uint64_t rr_stat(void *ctx, int i) {
    rr_ctx *c = (rr_ctx *)ctx;
    if (i == ST_WAIT_MODE) return (uint64_t)c->wait_mode;
    return i >= 0 && i < ST_N ? __atomic_load_n(&c->stat[i], __ATOMIC_RELAXED) : 0;
}

uint64_t rr_ep_stat(void *ctx, int n, int r, int which) {
    rr_ctx *c = (rr_ctx *)ctx;
    if (n < 0 || n > 1 || r < 0 || r > 1) return 0;
    return which == 0 ? __atomic_load_n(&c->ep[n][r].bytes, __ATOMIC_RELAXED) : (uint64_t)c->ep[n][r].gid_index;
}

void rr_destroy(void *ctx) {
    rr_ctx *c = (rr_ctx *)ctx;
    if (c == NULL) return;
    if (__atomic_exchange_n(&c->running, 0, __ATOMIC_ACQ_REL)) {
        pthread_mutex_lock(&c->mu);
        pthread_cond_signal(&c->cv);
        pthread_mutex_unlock(&c->mu);
        pthread_join(c->thread, NULL);
    }
    for (int n = 0; n < 2; n++)
        for (int r = 0; r < 2; r++) {
            rr_ep_t *e = &c->ep[n][r];
            if (e->qp) ibv_destroy_qp(e->qp);
            if (e->cq) ibv_destroy_cq(e->cq);
            if (e->mr) ibv_dereg_mr(e->mr);
            if (e->pd) ibv_dealloc_pd(e->pd);
            if (e->ctx) ibv_close_device(e->ctx);
        }
    if (c->region) cudaFreeHost(c->region);
    if (c->mutex_ready) {
        pthread_mutex_destroy(&c->post_mu);
        pthread_mutex_destroy(&c->mu);
        pthread_cond_destroy(&c->cv);
    }
    free(c);
}

}  // extern "C"
