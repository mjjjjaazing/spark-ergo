"""Unit tests for the quality, tool-calling, determinism, and KL-divergence gate."""

from __future__ import annotations

import http.server
import json
import math
import tempfile
import threading
import unittest
from pathlib import Path

from spark_ergo.eval_gate import (
    DEFAULT_QUALITY_SUITE,
    compute_token_kl_and_agreement,
    evaluate_case_response,
    run_quality_gate,
)


class _MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
    _call_seq = 0

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        user_msg = body["messages"][-1]["content"]

        if "lru_slot_select" in user_msg:
            msg = {"role": "assistant", "content": "def lru_slot_select(slots, hot):\n    if not slots: raise ValueError()"}
        elif "global KV bytes" in user_msg:
            msg = {"role": "assistant", "content": "16 * 512 = 8192.\nANSWER: 8192"}
        elif "17^3" in user_msg:
            msg = {"role": "assistant", "content": "4913 + 377 = 5290; 5290 mod 97 = 52.\nANSWER: 52"}
        elif "run_spark_doctor" in json.dumps(body.get("tools", [])):
            _MockOpenAIHandler._call_seq += 1
            msg = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{_MockOpenAIHandler._call_seq}",
                        "type": "function",
                        "function": {
                            "name": "run_spark_doctor",
                            "arguments": json.dumps({"profile": "tp4-ring-exl3-250", "live": True}),
                        },
                    }
                ],
            }
        elif "plan_expert_sharding" in json.dumps(body.get("tools", [])):
            _MockOpenAIHandler._call_seq += 1
            msg = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{_MockOpenAIHandler._call_seq}",
                        "type": "function",
                        "function": {
                            "name": "plan_expert_sharding",
                            "arguments": json.dumps({"model": "ergo-mxfp4", "tp_size": 4, "kv_dtype": "fp8"}),
                        },
                    }
                ],
            }
        else:
            msg = {"role": "assistant", "content": '{"model": "ergo", "tp_size": 4, "resident": true}'}

        resp = {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": msg,
                    "logprobs": {
                        "content": [
                            {
                                "token": "ok",
                                "logprob": -0.1,
                                "top_logprobs": [
                                    {"token": "ok", "logprob": -0.1},
                                    {"token": "alt", "logprob": -2.3},
                                ],
                            }
                        ]
                    },
                }
            ],
        }
        payload = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class TestEvalGate(unittest.TestCase):
    def test_kl_zero_for_identical_distributions(self) -> None:
        steps = [{"a": -0.2, "b": -1.7}, {"x": -0.05, "y": -3.0}]
        stats = compute_token_kl_and_agreement(steps, steps)
        self.assertEqual(stats["aligned_tokens"], 2)
        self.assertAlmostEqual(stats["mean_kl"], 0.0, places=9)
        self.assertAlmostEqual(stats["top1_agreement"], 1.0, places=9)

    def test_kl_matches_analytical_binary_distribution(self) -> None:
        # P = (0.8, 0.2), Q = (0.5, 0.5)
        ref = [{"a": math.log(0.8), "b": math.log(0.2)}]
        cand = [{"a": math.log(0.5), "b": math.log(0.5)}]
        expected_kl = 0.8 * math.log(0.8 / 0.5) + 0.2 * math.log(0.2 / 0.5)
        stats = compute_token_kl_and_agreement(ref, cand)
        self.assertAlmostEqual(stats["mean_kl"], expected_kl, places=6)

    def test_tool_call_validation_catches_wrong_arg(self) -> None:
        case = {
            "expected_tool_call": {
                "name": "run_spark_doctor",
                "required_args": {"profile": "tp4-ring-exl3-250", "live": True},
            }
        }
        bad_msg = {
            "tool_calls": [
                {"function": {"name": "run_spark_doctor", "arguments": '{"profile":"tp4-ring-exl3-250","live":false}'}}
            ]
        }
        ok, detail = evaluate_case_response(case, bad_msg)
        self.assertFalse(ok)
        self.assertIn("live", detail)

    def test_end_to_end_gate_and_reference_kl(self) -> None:
        server = http.server.HTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{port}"
            ref_report = run_quality_gate(url, "amazon-ergo-mxfp4", suite_path=DEFAULT_QUALITY_SUITE)
            self.assertTrue(ref_report["summary"]["gate_passed"])
            self.assertEqual(ref_report["summary"]["determinism_diffs"], 0)

            with tempfile.TemporaryDirectory() as tmp:
                ref_file = Path(tmp) / "ref.json"
                ref_file.write_text(json.dumps(ref_report), encoding="utf-8")
                cand_report = run_quality_gate(
                    url,
                    "amazon-ergo-exl3-250",
                    suite_path=DEFAULT_QUALITY_SUITE,
                    reference_path=ref_file,
                )
            self.assertTrue(cand_report["summary"]["gate_passed"])
            self.assertAlmostEqual(cand_report["summary"]["mean_kl"], 0.0, places=9)
            self.assertAlmostEqual(cand_report["summary"]["top1_agreement"], 1.0, places=9)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
