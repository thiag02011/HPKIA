"""HPKIA v2.0 Interactive Terminal Chat CLI (ChatML, Streaming, Hardware-Aware).

Implements RF-04 & Section 11:
  - Auto-selects DenseRuntime (`qwen2`, `qwen3`) or MoERuntime (`qwen2moe`) by reading header `meta.arch`
  - Maintains multi-turn ChatML conversation history (with Qwen3 `/no_think` vs `<think>` toggle)
  - Token-by-token streaming with live summary `[17.3 tok/s | free=483 MB | prefill=Full]`
  - Built-in slash commands: `/clear`, `/stats`, `/thinking`, `/help`, `/exit`
"""

from __future__ import annotations

import sys
from typing import Any, Dict, Iterable, List, Optional, TextIO, Union

from .contracts import BaseCartridgeRuntime
from .dense_runtime import DenseRuntime
from .format import read_hpkia_header
from .moe_runtime import MoERuntime

DEFAULT_SYSTEM_PROMPT = "You are a helpful, accurate, and concise AI assistant."


def load_runtime(
    path: str,
    max_seq: Union[int, str] = "auto",
    kv_fp8: Union[bool, str] = "auto",
    prefill_mode: str = "auto",
    dyn_thresh: Union[str, float] = "auto",
    verbose: bool = True,
    allow_unsupported: bool = False,
) -> BaseCartridgeRuntime:
    """Factory that inspects only the `.hpkia` JSON header and instantiates DenseRuntime or MoERuntime."""
    header, _ = read_hpkia_header(path)
    if header.meta.arch == "qwen2moe":
        return MoERuntime(
            hpkia_path=path,
            max_seq=max_seq,
            kv_fp8=kv_fp8,
            prefill_mode=prefill_mode,
            dyn_thresh=dyn_thresh,
            verbose=verbose,
            allow_unsupported=allow_unsupported,
        )
    return DenseRuntime(
        hpkia_path=path,
        max_seq=max_seq,
        kv_fp8=kv_fp8,
        prefill_mode=prefill_mode,
        verbose=verbose,
        allow_unsupported=allow_unsupported,
    )


def format_chatml_prompt(
    history: List[Dict[str, str]],
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    arch: str = "qwen2",
    thinking: bool = False,
) -> str:
    """Renders chat history using the prompt template for `arch` (Qwen ChatML, Llama 3, or Mistral)."""
    if arch == "llama":
        parts: List[str] = ["<|begin_of_text|>"]
        if system_prompt:
            parts.append(f"<|start_header_id|>system<|end_header_id|>\n\n{system_prompt}<|eot_id|>")
        for msg in history:
            parts.append(f"<|start_header_id|>{msg['role']}<|end_header_id|>\n\n{msg['content']}<|eot_id|>")
        parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        return "".join(parts)

    if arch == "mistral":
        parts = ["<s>"]
        first_user = True
        for msg in history:
            role = msg["role"]
            content = msg["content"]
            if role == "user":
                if first_user and system_prompt:
                    parts.append(f"[INST] {system_prompt}\n\n{content} [/INST]")
                else:
                    parts.append(f"[INST] {content} [/INST]")
                first_user = False
            elif role == "assistant":
                parts.append(f" {content}</s>")
        return "".join(parts)

    parts = []
    if system_prompt:
        parts.append(f"<|im_start|>system\n{system_prompt}<|im_end|>\n")

    for i, msg in enumerate(history):
        role = msg["role"]
        content = msg["content"]
        if arch == "qwen3" and role == "user" and i == len(history) - 1 and not thinking:
            if "/no_think" not in content:
                content = f"{content} /no_think"
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")

    if arch == "qwen3" and not thinking:
        parts.append("<|im_start|>assistant\n<think>\n\n</think>\n")
    else:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)


class ChatSession:
    """Interactive ChatML REPL session decoupled from stdin/stdout for easy TDD testing."""

    def __init__(
        self,
        runtime: BaseCartridgeRuntime,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 0,
        repetition_penalty: float = 1.1,
        single_turn: bool = True,
        thinking: bool = False,
        out_stream: Optional[TextIO] = None,
    ):
        self.runtime = runtime
        self.system_prompt = system_prompt
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.repetition_penalty = float(repetition_penalty)
        self.single_turn = bool(single_turn)
        self.thinking = bool(thinking)
        self.out = out_stream if out_stream is not None else sys.stdout
        self.history: List[Dict[str, str]] = []

    def _emit(self, text: str) -> None:
        self.out.write(text)
        self.out.flush()

    def _format_stats_line(self) -> str:
        st = self.runtime.stats()
        tps = st.get("last_tps", 0.0)
        free_mb = st.get("cuda_free_mb", 0.0)
        pf = st.get("prefill_mode", "N/A")
        return f"[{tps:.2f} tok/s | free={free_mb:.0f} MB | prefill={pf}]"

    def handle_command(self, cmd: str) -> bool:
        """Handles a slash command. Returns False if session should exit."""
        c = cmd.strip().lower()
        if c in ("/exit", "/quit"):
            self._emit("Bye.\n")
            return False
        if c == "/clear":
            self.history.clear()
            self._emit("Conversation history cleared.\n")
            return True
        if c == "/thinking":
            self.thinking = not self.thinking
            self._emit(f"Qwen3 thinking mode: {'ON' if self.thinking else 'OFF'}\n")
            return True
        if c == "/stats":
            st = self.runtime.stats()
            self._emit(
                f"Stats: file={st.get('file')} | arch={st.get('arch')} | profile={st.get('profile')} | "
                f"kd_steps={st.get('kd_steps', 0)} | max_seq={st.get('max_seq')} | "
                f"prefill={st.get('prefill_mode')} | last_tps={st.get('last_tps', 0.0):.2f} tok/s | "
                f"CUDA free={st.get('cuda_free_mb', 0.0):.0f}/{st.get('vram_total_mb', 0.0):.0f} MB\n"
            )
            return True
        if c == "/help":
            self._emit("Commands: /clear | /stats | /thinking | /help | /exit\n")
            return True
        self._emit(f"Unknown command: {cmd.strip()}. Type /help for available commands.\n")
        return True

    def send_message(self, user_text: str) -> str:
        """Appends user message, streams assistant response, updates history, and returns full reply."""
        st = self.runtime.stats()
        arch = str(st.get("arch", "qwen2"))
        self.history.append({"role": "user", "content": user_text})
        prompt = format_chatml_prompt(
            self.history,
            system_prompt=self.system_prompt,
            arch=arch,
            thinking=self.thinking,
        )

        reply_chunks: List[str] = []
        self._emit("Assistant: ")
        for chunk in self.runtime.generate_stream(
            prompt=prompt,
            max_tokens=self.max_tokens,
            temp=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            stop_strs=["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "</s>"],
            repetition_penalty=self.repetition_penalty,
        ):
            reply_chunks.append(chunk)
            self._emit(chunk)

        reply = "".join(reply_chunks).strip()
        self.history.append({"role": "assistant", "content": reply})
        self._emit(f"\n{self._format_stats_line()}\n")
        if self.single_turn:
            self.history.clear()
            self._emit("Cache limpo.\n")
        return reply

    def run_repl(self, lines: Optional[Iterable[str]] = None) -> None:
        """Runs interactive REPL loop reading from `lines` (for testing) or stdin."""
        st = self.runtime.stats()
        self._emit(
            f"HPKIA v2.0 Chat CLI | {st.get('file')} ({st.get('arch')} / {st.get('profile')}) | "
            f"prefill={st.get('prefill_mode')} | max_seq={st.get('max_seq')} | "
            f"CUDA free={st.get('cuda_free_mb', 0.0):.0f} MB\n"
            "Type your message, or /help, /stats, /clear, /thinking, /exit.\n"
        )
        if lines is not None:
            for raw_line in lines:
                text = raw_line.strip()
                if not text:
                    continue
                if text.startswith("/"):
                    if not self.handle_command(text):
                        break
                else:
                    self.send_message(text)
            return

        while True:
            try:
                self._emit("\nYou: ")
                raw_line = input()
            except (EOFError, KeyboardInterrupt):
                self._emit("\nBye.\n")
                break
            text = raw_line.strip()
            if not text:
                continue
            if text.startswith("/"):
                if not self.handle_command(text):
                    break
            else:
                self.send_message(text)


def run_chat_cli(
    hpkia_path: str,
    max_seq: Union[int, str] = "auto",
    kv_fp8: Union[bool, str] = "auto",
    prefill_mode: str = "auto",
    dyn_thresh: Union[str, float] = "auto",
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 0,
    repetition_penalty: float = 1.1,
    single_turn: bool = True,
    max_tokens: int = 512,
    thinking: bool = False,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> None:
    runtime = load_runtime(
        hpkia_path,
        max_seq=max_seq,
        kv_fp8=kv_fp8,
        prefill_mode=prefill_mode,
        dyn_thresh=dyn_thresh,
    )
    session = ChatSession(
        runtime=runtime,
        system_prompt=system_prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        single_turn=single_turn,
        thinking=thinking,
    )
    session.run_repl()
