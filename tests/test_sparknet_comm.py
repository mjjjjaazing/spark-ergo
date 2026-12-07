"""Unit tests for sparknet CudaCommunicator integration."""

from __future__ import annotations

import unittest

from spark_ergo.vllm_plugin.sparknet_comm import sparknet_enabled_from_env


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
