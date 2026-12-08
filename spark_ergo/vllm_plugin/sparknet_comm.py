"""vLLM CudaCommunicator integration for `sparknet` switchless RoCE one-shot collectives.

Hooks `vllm.distributed.device_communicators.cuda_communicator.CudaCommunicator`
from the `spark-ergo` vLLM plugin so the TP group routes eligible decode/verify
`all_reduce` and `all_gather` collectives through `SparknetOneShotAllReduce`
(switchless `ring4` / `direct` / `switched` RDMA one-shot kernels) with CUDA
graph capture support and explicit PyNCCL handling for larger prefill collectives.

Activated when `SPARK_ERGO_SPARKNET=1` (or when `SPARKNET_ROCE_TOPOLOGY` is set
and `SPARK_ERGO_SPARKNET` is not `"0"`). `reduce_scatter(dim=0)` additionally routes
through sparknet only with `SPARK_ERGO_SPARKNET_REDUCE_SCATTER=1` (default off: its
fixed rank-order FP32 accumulation is not bit-identical to PyNCCL).
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

logger = logging.getLogger("vllm.spark_ergo.sparknet_comm")

_PATCHED = False


def sparknet_enabled_from_env(env: dict[str, str] | None = None) -> bool:
    """Return True when sparknet one-shot RoCE collectives should be active."""
    source = os.environ if env is None else env
    explicit = source.get("SPARK_ERGO_SPARKNET")
    if explicit is not None:
        return explicit.strip().lower() not in ("", "0", "false", "no", "off")
    return bool(source.get("SPARKNET_ROCE_TOPOLOGY", "").strip())


def sparknet_reduce_scatter_enabled_from_env(env: dict[str, str] | None = None) -> bool:
    """Return True when the opt-in sparknet one-shot `reduce_scatter(dim=0)` is requested."""
    source = os.environ if env is None else env
    value = source.get("SPARK_ERGO_SPARKNET_REDUCE_SCATTER", "0").strip().lower()
    return value in ("1", "true", "yes", "on")


def sparknet_reduce_scatter(
    communicator: Any, input_: torch.Tensor, dim: int, fallback: Any
) -> torch.Tensor:
    """Dispatch an eligible contiguous dim-0 reduce-scatter to sparknet, else `fallback`."""
    comm = getattr(communicator, "_sparknet_roce_comm", None)
    if (
        comm is not None
        and not comm.disabled
        and input_.dim() > 0
        and dim % input_.dim() == 0
        and input_.is_contiguous()
        and sparknet_reduce_scatter_enabled_from_env()
        and comm.should_reduce_scatter(input_, 0)
    ):
        return comm.reduce_scatter(input_, 0)
    return fallback(communicator, input_, dim)


def install_sparknet_communicator_patch() -> bool:
    """Monkeypatch vLLM's `CudaCommunicator` to use `SparknetOneShotAllReduce` on TP.

    Safe and idempotent; returns True if the patch is installed.
    """
    global _PATCHED
    if _PATCHED:
        return True
    if not sparknet_enabled_from_env():
        return False

    try:
        from vllm.config import get_current_vllm_config_or_none
        from vllm.distributed import parallel_state
        from vllm.distributed.device_communicators.cuda_communicator import (
            CudaCommunicator,
        )
    except Exception:
        return False

    # vLLM's default configuration has handlers only on its own logger.
    sparknet_logger = logging.getLogger("sparknet.integration.vllm.roce_all_reduce")
    vllm_logger = logging.getLogger("vllm")
    if not sparknet_logger.hasHandlers() and vllm_logger.handlers:
        for handler in vllm_logger.handlers:
            sparknet_logger.addHandler(handler)
        sparknet_logger.setLevel(vllm_logger.getEffectiveLevel())

    orig_init = CudaCommunicator.__init__
    orig_all_reduce = CudaCommunicator.all_reduce
    orig_all_gather = CudaCommunicator.all_gather
    orig_reduce_scatter = CudaCommunicator.reduce_scatter
    orig_destroy = CudaCommunicator.destroy
    orig_init_group = parallel_state.init_model_parallel_group

    def _patched_init_group(
        group_ranks: list[list[int]],
        local_rank: int,
        backend: str,
        use_message_queue_broadcaster: bool = False,
        group_name: str | None = None,
        use_device_communicator: bool = True,
        use_all2all: bool = False,
    ) -> Any:
        if group_name == "ep" and use_device_communicator and not use_all2all:
            config = get_current_vllm_config_or_none()
            if config is not None and config.model_config is not None:
                parallel = config.parallel_config
                quant = config.quant_config
                if (
                    not parallel.enable_expert_parallel
                    and parallel.data_parallel_size == 1
                    and parallel.tensor_parallel_size > 1
                    and quant is not None
                    and quant.get_name() == "exl3"
                    and "ErgoForCausalLM" in config.model_config.architectures
                ):
                    # vLLM still uses the EP group's rank metadata for MoE models.
                    use_device_communicator = False
                    logger.info("spark-ergo: skipped EP device communicator for EXL3 TP MoE")
        return orig_init_group(
            group_ranks,
            local_rank,
            backend,
            use_message_queue_broadcaster=use_message_queue_broadcaster,
            group_name=group_name,
            use_device_communicator=use_device_communicator,
            use_all2all=use_all2all,
        )

    def _patched_init(
        self: Any,
        cpu_group: Any,
        device: torch.device | None = None,
        device_group: Any = None,
        unique_name: str = "",
        global_ranks: list[int] | None = None,
        global_world_size: int | None = None,
        tcp_store_group: Any = None,
        use_all2all: bool = False,
    ) -> None:
        orig_init(
            self,
            cpu_group=cpu_group,
            device=device,
            device_group=device_group,
            unique_name=unique_name,
            global_ranks=global_ranks,
            global_world_size=global_world_size,
            tcp_store_group=tcp_store_group,
            use_all2all=use_all2all,
        )
        self._sparknet_roce_comm = None

        if not sparknet_enabled_from_env():
            return
        if unique_name.split(":")[0] != "tp" or self.world_size <= 1:
            return
        if not self.use_custom_allreduce:
            raise ValueError(
                "sparknet one-shot collectives require custom all-reduce "
                "(do not pass --disable-custom-all-reduce)"
            )

        from sparknet.integration.vllm import SparknetOneShotAllReduce
        from vllm.distributed.parallel_state import in_the_same_node_as

        comm = SparknetOneShotAllReduce(
            group=self.cpu_group,
            device_group=self.device_group,
            device=self.device,
            global_ranks=self.ranks,
            nccl_available=(
                self.pynccl_comm is not None and not self.pynccl_comm.disabled
            ),
            in_the_same_node=in_the_same_node_as(self.cpu_group, source_rank=0),
        )
        # vLLM's parallel_state._registers_graph_buffers reads this attribute on ca_comm.
        comm.registers_graph_buffers = False

        if not comm.disabled:
            self._sparknet_roce_comm = comm
            self.ca_comm = comm
            # Enforce explicit two-backend policy (sparknet + PyNCCL) on multi-node TP.
            self.symm_mem_comm = None
            self.fi_ar_comm = None
            self.fi_pcie_ipc_ar_comm = None
            self.use_torch_symm_mem = False
            self.use_flashinfer_allreduce = False
            self.use_flashinfer_pcie_ipc_allreduce = False
            if self.rank == 0:
                logger.info(
                    "spark-ergo: wired SparknetOneShotAllReduce on group '%s' "
                    "(dispatch <=%d B, capacity=%d B, all_gather <=%d B).",
                    self.unique_name or "tp",
                    comm.all_reduce_max_bytes,
                    comm.all_reduce_capacity_bytes,
                    comm.all_gather_max_bytes,
                )

    def _patched_all_reduce(self: Any, input_: torch.Tensor) -> torch.Tensor:
        comm = getattr(self, "_sparknet_roce_comm", None)
        if comm is not None and not comm.disabled:
            if comm.should_custom_ar(input_):
                out = comm.custom_all_reduce(input_)
                if out is None:
                    raise RuntimeError("SparknetOneShotAllReduce returned None")
                return out
            if self.pynccl_comm is None or self.pynccl_comm.disabled:
                raise RuntimeError(
                    "Sparknet one-shot policy requires an active PyNCCL communicator "
                    "for ineligible collective inputs"
                )
            out = self.pynccl_comm.all_reduce(input_)
            if out is None:
                raise RuntimeError("PyNCCL all_reduce returned None")
            return out
        return orig_all_reduce(self, input_)

    def _patched_all_gather(
        self: Any, input_: torch.Tensor, dim: int = -1
    ) -> torch.Tensor:
        comm = getattr(self, "_sparknet_roce_comm", None)
        if comm is not None and not comm.disabled:
            norm_dim = dim + input_.dim() if dim < 0 else dim
            if comm.should_all_gather(input_, norm_dim):
                return comm.all_gather(input_, norm_dim)
        return orig_all_gather(self, input_, dim)

    def _patched_reduce_scatter(
        self: Any, input_: torch.Tensor, dim: int = -1
    ) -> torch.Tensor:
        return sparknet_reduce_scatter(self, input_, dim, orig_reduce_scatter)

    def _patched_destroy(self: Any) -> None:
        comm = getattr(self, "_sparknet_roce_comm", None)
        if comm is not None:
            try:
                comm.close()
            finally:
                self._sparknet_roce_comm = None
                if self.ca_comm is comm:
                    self.ca_comm = None
        orig_destroy(self)

    parallel_state.init_model_parallel_group = _patched_init_group
    CudaCommunicator.__init__ = _patched_init  # type: ignore[method-assign]
    CudaCommunicator.all_reduce = _patched_all_reduce  # type: ignore[method-assign]
    CudaCommunicator.all_gather = _patched_all_gather  # type: ignore[method-assign]
    CudaCommunicator.reduce_scatter = _patched_reduce_scatter  # type: ignore[method-assign]
    CudaCommunicator.destroy = _patched_destroy  # type: ignore[method-assign]
    _PATCHED = True
    return True
