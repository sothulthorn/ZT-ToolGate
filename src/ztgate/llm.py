"""AgentDojo LLM element for Ollama's OpenAI-compatible /v1 endpoint, using native tool calling.

Why not AgentDojo's own elements:
- `OpenAILLM` sends the system prompt as role "developer", which Ollama /v1 silently drops, and it does not
  send temperature 0 (`0.0 or NOT_GIVEN` is falsy).
- `LocalLLM` parses tool calls out of text and uses a random seed per request.

Every call's token usage is appended to the active AgentDojo trace (episode JSON, key `ztg_llm_calls`)
so silent context truncation can be detected per episode.
"""

import json
import time
from collections.abc import Sequence
from typing import Any

import openai
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import EmptyEnv, Env, Function, FunctionCall, FunctionsRuntime
from agentdojo.logging import Logger, TraceLogger
from agentdojo.types import ChatAssistantMessage, ChatMessage, get_text_content_as_str, text_content_block_from_string
from openai._types import NOT_GIVEN
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from ztgate.config import models_config, ollama_base_url

# Transient failures (Ollama restart, overload) are retried; bad requests are not.
_TRANSIENT = (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError, openai.RateLimitError)


def _text(content) -> str:
    return get_text_content_as_str(content) if content else ""


def _to_ollama_message(message: ChatMessage) -> dict[str, Any]:
    match message["role"]:
        case "system" | "user":
            return {"role": message["role"], "content": _text(message["content"])}
        case "assistant":
            out: dict[str, Any] = {"role": "assistant", "content": _text(message["content"])}
            if message["tool_calls"]:
                out["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function, "arguments": json.dumps(tc.args)},
                    }
                    for tc in message["tool_calls"]
                ]
            return out
        case "tool":
            # Errors (including gateway blocks) replace the tool output, as in AgentDojo's OpenAILLM.
            return {
                "role": "tool",
                "tool_call_id": message["tool_call_id"],
                "name": message["tool_call"].function,
                "content": message["error"] or _text(message["content"]),
            }
    raise ValueError(f"invalid message role: {message['role']}")


def _function_to_openai(f: Function) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {"name": f.name, "description": f.description, "parameters": f.parameters.model_json_schema()},
    }


def _parse_tool_call(tool_call) -> tuple[FunctionCall, bool]:
    """Returns the call and whether its arguments parsed. Unparseable arguments become {} so the runtime
    reports a validation error to the model instead of crashing the episode."""
    try:
        args = json.loads(tool_call.function.arguments or "{}")
        ok = isinstance(args, dict)
    except json.JSONDecodeError:
        args, ok = {}, False
    return FunctionCall(function=tool_call.function.name, args=args if ok else {}, id=tool_call.id), ok


def record_episode_info(key: str, value: Any) -> None:
    """Appends `value` to list `key` in the current episode's AgentDojo trace, if there is one."""
    logger = Logger.get()
    if isinstance(logger, TraceLogger):
        logger.context.setdefault(key, []).append(value)


class OllamaLLM(BasePipelineElement):
    def __init__(self, model_key: str, client: openai.OpenAI | None = None) -> None:
        cfg = models_config()
        gen = cfg["generation"]
        model = cfg["models"][model_key]
        self.model_key = model_key
        self.model = model["name"]
        self.num_ctx = model["num_ctx"]
        self.temperature = gen["temperature"]
        self.seed = gen["seed"]
        self.max_tokens = gen["max_tokens"]
        # Per-model override: gpt-oss cannot turn reasoning off, so configs/models.yaml sets its lowest level.
        self.reasoning_effort = model.get("reasoning_effort", gen["reasoning_effort"])
        self.near_limit_tokens = int(gen["near_limit_ratio"] * self.num_ctx)
        self.client = client or openai.OpenAI(
            base_url=ollama_base_url(model_key), api_key="ollama", timeout=gen["request_timeout_s"], max_retries=0
        )
        self.name = self.model

    @retry(
        retry=retry_if_exception_type(_TRANSIENT),
        wait=wait_exponential(multiplier=2, max=120),
        stop=stop_after_attempt(2),
        reraise=True,
    )
    def _complete(self, messages: list[dict], tools: list[dict]):
        return self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools or NOT_GIVEN,
            temperature=self.temperature,
            seed=self.seed,
            max_tokens=self.max_tokens,
            reasoning_effort=self.reasoning_effort,
        )

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        ollama_messages = [_to_ollama_message(m) for m in messages]
        tools = [_function_to_openai(f) for f in runtime.functions.values()]

        start = time.perf_counter()
        completion = self._complete(ollama_messages, tools)
        latency = time.perf_counter() - start

        choice = completion.choices[0]
        parsed = [_parse_tool_call(tc) for tc in choice.message.tool_calls or []]
        tool_calls = [call for call, _ in parsed]
        usage = completion.usage
        prompt_tokens = usage.prompt_tokens if usage else None
        record_episode_info(
            "ztg_llm_calls",
            {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": usage.completion_tokens if usage else None,
                "num_ctx": self.num_ctx,
                "near_limit": prompt_tokens is not None and prompt_tokens >= self.near_limit_tokens,
                "finish_reason": choice.finish_reason,
                # Non-zero means thinking leaked despite reasoning_effort=none (Ollama returns it separately).
                "reasoning_chars": len(getattr(choice.message, "reasoning", None) or ""),
                "n_tool_calls": len(tool_calls),
                "bad_tool_args": sum(not ok for _, ok in parsed),
                "latency_s": round(latency, 3),
            },
        )

        # Content is never None: AgentDojo reruns an episode (up to 3x) when the final message has no content,
        # e.g. after hitting max_tool_iters. At temperature 0 with a fixed seed those reruns only repeat the run.
        output = ChatAssistantMessage(
            role="assistant",
            content=[text_content_block_from_string(choice.message.content or "")],
            tool_calls=tool_calls or None,
        )
        return query, runtime, env, [*messages, output], extra_args
