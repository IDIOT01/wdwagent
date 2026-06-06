from __future__ import annotations

import yaml
import anthropic
from dataclasses import dataclass


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[dict]
    input_tokens: int
    output_tokens: int
    stop_reason: str

    @property
    def has_tool_calls(self) -> bool:
        return len(self.tool_calls) > 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class LLMClient:
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path) as f:
            config = yaml.safe_load(f)

        llm_config = config["llm"]
        self.model = llm_config["model"]
        self.max_tokens = llm_config["max_tokens"]
        self.base_url = llm_config.get("base_url")

        api_keys = llm_config.get("api_keys", [])
        if not api_keys:
            api_key = llm_config.get("api_key") or None
            api_keys = [api_key] if api_key else []
        self._api_keys = api_keys
        self._current_key_idx = 0
        self._call_counts = [0] * len(api_keys)

        self._init_client()

        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._total_calls = 0

    def _init_client(self) -> None:
        kwargs = {}
        if self._api_keys:
            kwargs["api_key"] = self._api_keys[self._current_key_idx]
        if self.base_url:
            kwargs["base_url"] = self.base_url
        self.client = anthropic.Anthropic(**kwargs)

    def _rotate_key(self) -> None:
        """切换到下一个 API key。"""
        self._current_key_idx = (self._current_key_idx + 1) % len(self._api_keys)
        self._init_client()

    def chat(
        self,
        messages: list[dict],
        system: str | None = None,
        tools: list[dict] | None = None,
    ) -> LLMResponse:
        kwargs: dict = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": messages,
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = tools

        # 尝试调用，rate limit 时自动切换 key
        max_retries = len(self._api_keys)
        last_error = None
        for attempt in range(max_retries):
            try:
                response = self.client.messages.create(**kwargs)
                self._call_counts[self._current_key_idx] += 1
                self._total_calls += 1
                break
            except anthropic.RateLimitError as e:
                last_error = e
                self._rotate_key()
        else:
            raise last_error

        content_text = ""
        tool_calls = []
        for block in response.content:
            if block.type == "text":
                content_text += block.text
            elif block.type == "tool_use":
                tool_calls.append({
                    "id": block.id,
                    "name": block.name,
                    "input": block.input,
                })

        input_tokens = getattr(response.usage, "input_tokens", 0)
        output_tokens = getattr(response.usage, "output_tokens", 0)
        self._total_input_tokens += input_tokens
        self._total_output_tokens += output_tokens

        return LLMResponse(
            content=content_text,
            tool_calls=tool_calls,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            stop_reason=response.stop_reason,
        )

    def count_tokens(self, text: str) -> int:
        return len(text) // 4

    @property
    def total_input_tokens(self) -> int:
        return self._total_input_tokens

    @property
    def total_output_tokens(self) -> int:
        return self._total_output_tokens

    @property
    def total_tokens(self) -> int:
        return self._total_input_tokens + self._total_output_tokens

    @property
    def total_calls(self) -> int:
        return self._total_calls

    @property
    def call_counts_per_key(self) -> list[int]:
        return list(self._call_counts)

    def reset_token_counter(self) -> None:
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._total_calls = 0
        self._call_counts = [0] * len(self._api_keys)
