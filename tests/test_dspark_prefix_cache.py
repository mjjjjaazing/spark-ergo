"""Unit tests for the opt-in DSpark Pool 1 backed-block prefix-cache patch."""

from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

from spark_ergo.vllm_plugin import _install_dspark_cache_backed_blocks_patch


def _make_fake_vllm_module():
    class FakeDFlashSlidingWindowManager:
        @classmethod
        def reachable_block_mask(cls, start_block, end_block, *args, **kwargs):
            return [False] * (end_block - start_block)

    vllm_mod = types.ModuleType("vllm")
    v1_mod = types.ModuleType("vllm.v1")
    core_mod = types.ModuleType("vllm.v1.core")
    st_mod = types.ModuleType("vllm.v1.core.single_type_kv_cache_manager")
    st_mod.DFlashSlidingWindowManager = FakeDFlashSlidingWindowManager  # type: ignore[attr-defined]
    return {
        "vllm": vllm_mod,
        "vllm.v1": v1_mod,
        "vllm.v1.core": core_mod,
        "vllm.v1.core.single_type_kv_cache_manager": st_mod,
    }, FakeDFlashSlidingWindowManager


class TestDSparkPrefixCachePatch(unittest.TestCase):
    def test_patch_disabled_by_default(self) -> None:
        fake_mods, cls = _make_fake_vllm_module()
        with mock.patch.dict(sys.modules, fake_mods), mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SPARK_ERGO_DSPARK_CACHE_BACKED_BLOCKS", None)
            _install_dspark_cache_backed_blocks_patch()
            self.assertEqual(cls.reachable_block_mask(0, 4, 64, 64, None, 8192, (37692,)), [False] * 4)

    def test_patch_enabled_caches_all_backed_blocks_and_is_idempotent(self) -> None:
        fake_mods, cls = _make_fake_vllm_module()
        with (
            mock.patch.dict(sys.modules, fake_mods),
            mock.patch.dict(os.environ, {"SPARK_ERGO_DSPARK_CACHE_BACKED_BLOCKS": "1"}),
        ):
            _install_dspark_cache_backed_blocks_patch()
            self.assertIsNone(cls.reachable_block_mask(0, 4, 64, 64, None, 8192, (37692,)))
            fn_after_first = cls.reachable_block_mask.__func__
            _install_dspark_cache_backed_blocks_patch()
            self.assertIs(cls.reachable_block_mask.__func__, fn_after_first)


if __name__ == "__main__":
    unittest.main()
