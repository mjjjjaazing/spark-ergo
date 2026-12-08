"""Unit tests for sparknet CudaCommunicator integration."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from spark_ergo.vllm_plugin.sparknet_comm import (
    sparknet_enabled_from_env,
    sparknet_reduce_scatter,
    sparknet_reduce_scatter_enabled_from_env,
)


class _FakeTensor:
    def __init__(self, ndim: int = 3, contiguous: bool = True) -> None:
        self._ndim, self._contiguous = ndim, contiguous

    def dim(self) -> int:
        return self._ndim

    def is_contiguous(self) -> bool:
        return self._contiguous


class _FakeSparknet:
    def __init__(self, eligible: bool = True, disabled: bool = False) -> None:
        self.eligible, self.disabled, self.calls = eligible, disabled, []

    def should_reduce_scatter(self, inp: object, dim: int) -> bool:
        self.calls.append(("should", dim))
        return self.eligible

    def reduce_scatter(self, inp: object, dim: int) -> str:
        self.calls.append(("reduce_scatter", dim))
        return "sparknet"


class _FakeCommunicator:
    def __init__(self, comm: _FakeSparknet | None) -> None:
        self._sparknet_roce_comm = comm


def _pynccl(communicator: object, inp: object, dim: int) -> tuple[str, int]:
    return ("pynccl", dim)


class TestSparknetComm(unittest.TestCase):
    def test_topology_enables_sparknet_in_the_absence_of_an_override(self) -> None:
        self.assertFalse(sparknet_enabled_from_env({}))
        self.assertFalse(sparknet_enabled_from_env({"SPARKNET_ROCE_TOPOLOGY": "   "}))
        self.assertTrue(sparknet_enabled_from_env({"SPARKNET_ROCE_TOPOLOGY": "ring4"}))

    def test_explicit_setting_takes_precedence_over_topology(self) -> None:
        for enabled in ("1", " true "):
            with self.subTest(enabled=enabled):
                self.assertTrue(sparknet_enabled_from_env({"SPARK_ERGO_SPARKNET": enabled}))
        for disabled in ("", "0", "False", "no", " OFF "):
            with self.subTest(disabled=disabled):
                self.assertFalse(sparknet_enabled_from_env({
                    "SPARK_ERGO_SPARKNET": disabled,
                    "SPARKNET_ROCE_TOPOLOGY": "ring4",
                }))


class TestSparknetReduceScatter(unittest.TestCase):
    def _dispatch(self, env: str | None, comm: _FakeSparknet | None, inp: _FakeTensor, dim: int):
        environ = {k: v for k, v in os.environ.items() if k != "SPARK_ERGO_SPARKNET_REDUCE_SCATTER"}
        if env is not None:
            environ["SPARK_ERGO_SPARKNET_REDUCE_SCATTER"] = env
        with patch.dict(os.environ, environ, clear=True):
            return sparknet_reduce_scatter(_FakeCommunicator(comm), inp, dim, _pynccl)

    def test_env_parsing_defaults_off(self) -> None:
        self.assertFalse(sparknet_reduce_scatter_enabled_from_env({}))
        for disabled in ("", "0", "false", "off"):
            self.assertFalse(sparknet_reduce_scatter_enabled_from_env(
                {"SPARK_ERGO_SPARKNET_REDUCE_SCATTER": disabled}))
        for enabled in ("1", " TRUE ", "on"):
            self.assertTrue(sparknet_reduce_scatter_enabled_from_env(
                {"SPARK_ERGO_SPARKNET_REDUCE_SCATTER": enabled}))

    def test_default_off_keeps_pynccl(self) -> None:
        comm = _FakeSparknet()
        self.assertEqual(self._dispatch(None, comm, _FakeTensor(), 0), ("pynccl", 0))
        self.assertEqual(self._dispatch("0", comm, _FakeTensor(), 0), ("pynccl", 0))
        self.assertEqual(comm.calls, [])

    def test_opt_in_dispatches_dim0_to_sparknet(self) -> None:
        for dim in (0, -3):
            with self.subTest(dim=dim):
                comm = _FakeSparknet()
                self.assertEqual(self._dispatch("1", comm, _FakeTensor(ndim=3), dim), "sparknet")
                self.assertEqual(comm.calls, [("should", 0), ("reduce_scatter", 0)])

    def test_non_dim0_falls_back(self) -> None:
        for dim in (1, -1, 2):
            with self.subTest(dim=dim):
                comm = _FakeSparknet()
                self.assertEqual(self._dispatch("1", comm, _FakeTensor(ndim=3), dim), ("pynccl", dim))
                self.assertEqual(comm.calls, [])

    def test_ineligible_inputs_fall_back(self) -> None:
        comm = _FakeSparknet(eligible=False)
        self.assertEqual(self._dispatch("1", comm, _FakeTensor(), 0), ("pynccl", 0))
        self.assertEqual(comm.calls, [("should", 0)])
        comm = _FakeSparknet()
        self.assertEqual(self._dispatch("1", comm, _FakeTensor(contiguous=False), 0), ("pynccl", 0))
        self.assertEqual(self._dispatch("1", comm, _FakeTensor(ndim=0), 0), ("pynccl", 0))
        self.assertEqual(comm.calls, [])
        self.assertEqual(self._dispatch("1", _FakeSparknet(disabled=True), _FakeTensor(), 0), ("pynccl", 0))
        self.assertEqual(self._dispatch("1", None, _FakeTensor(), 0), ("pynccl", 0))
