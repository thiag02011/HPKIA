# Copyright 2026 HPKIA Authors
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Original repository: https://github.com/thiag02011/HPKIA

"""Phase 4 TDD Tests: Chat CLI (ChatML, Qwen3 /no_think & <think>, Streaming, Slash Commands)."""

from __future__ import annotations

import io
import unittest

from engine.v2_triton.chat_cli import ChatSession, format_chatml_prompt
from tests.mocks.mock_runtime import MockCartridgeRuntime


class TestChatCLI(unittest.TestCase):
    def test_chatml_formatting_qwen2_vs_qwen3_thinking(self):
        hist = [{"role": "user", "content": "Explain RVQ"}]

        p_q2 = format_chatml_prompt(hist, system_prompt="Sys", arch="qwen2", thinking=False)
        self.assertIn("<|im_start|>system\nSys<|im_end|>\n", p_q2)
        self.assertIn("<|im_start|>user\nExplain RVQ<|im_end|>\n", p_q2)
        self.assertTrue(p_q2.endswith("<|im_start|>assistant\n"))
        self.assertNotIn("/no_think", p_q2)

        p_q3_no_think = format_chatml_prompt(hist, system_prompt="Sys", arch="qwen3", thinking=False)
        self.assertIn("Explain RVQ /no_think", p_q3_no_think)
        self.assertTrue(p_q3_no_think.endswith("<|im_start|>assistant\n<think>\n\n</think>\n"))

        p_q3_think = format_chatml_prompt(hist, system_prompt="Sys", arch="qwen3", thinking=True)
        self.assertNotIn("/no_think", p_q3_think)
        self.assertTrue(p_q3_think.endswith("<|im_start|>assistant\n"))

    def test_repl_streaming_and_slash_commands(self):
        rt = MockCartridgeRuntime(arch="qwen3", profile="p3c", cuda_free_mb=483.0).load("qwen3_14b_p3c.hpkia")
        buf = io.StringIO()
        sess = ChatSession(rt, thinking=False, out_stream=buf)

        sess.run_repl(
            lines=[
                "Hello HPKIA",
                "/stats",
                "/thinking",
                "Now think deeply",
                "/clear",
                "/help",
                "/exit",
            ]
        )
        out = buf.getvalue()
        self.assertIn("HPKIA v2.0 Chat CLI", out)
        self.assertIn("Assistant: Hello from HPKIA v2 mock runtime!", out)
        self.assertIn("[17.28 tok/s | free=483 MB | prefill=Full]", out)
        self.assertIn("Cache limpo.", out)
        self.assertIn("Stats: file=qwen3_14b_p3c.hpkia", out)
        self.assertIn("Qwen3 thinking mode: ON", out)
        self.assertIn("Conversation history cleared.", out)
        self.assertIn("Commands: /clear | /stats", out)
        self.assertIn("Bye.", out)

        # Verify history cleared and prompts reflected thinking toggle
        self.assertEqual(len(sess.history), 0)
        self.assertEqual(len(rt.prompts_seen), 2)
        self.assertIn("/no_think", rt.prompts_seen[0])
        self.assertNotIn("/no_think", rt.prompts_seen[1])

    def test_prompt_templates_llama_and_mistral(self):
        hist = [{"role": "user", "content": "Hello"}]
        p_llama = format_chatml_prompt(hist, system_prompt="Sys", arch="llama")
        self.assertIn("<|begin_of_text|>", p_llama)
        self.assertIn("<|start_header_id|>system<|end_header_id|>", p_llama)
        self.assertIn("<|eot_id|><|start_header_id|>assistant<|end_header_id|>", p_llama)

        p_mistral = format_chatml_prompt(hist, system_prompt="Sys", arch="mistral")
        self.assertIn("<s>[INST] Sys\n\nHello [/INST]", p_mistral)


if __name__ == "__main__":
    unittest.main()
