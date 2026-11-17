"""AgentDojo adapter for the PEP: a tools executor that asks the gateway before each tool runs.

allow             -> run the tool as AgentDojo's ToolsExecutor does
deny / approval   -> do not run it; return the gateway's message as the tool error (approval counts as blocked)
                     unless the gateway auto-approves (exploratory runs), which runs an approval like an allow

Gateway messages go in the tool result's `error` field, which LLM elements send instead of the output. This
keeps them out of the C3 spotlighting delimiters, which are meant for untrusted tool output only.
"""

from ast import literal_eval
from collections.abc import Callable, Sequence
from typing import Any

from agentdojo.agent_pipeline.llms.google_llm import EMPTY_FUNCTION_NAME
from agentdojo.agent_pipeline.tool_execution import ToolsExecutor, is_string_list, tool_result_to_str
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionReturnType, FunctionsRuntime
from agentdojo.logging import Logger, TraceLogger
from agentdojo.types import ChatMessage, ChatToolResultMessage, text_content_block_from_string

from ztgate.pep.core import Gateway

# ---------------------------------------------------------------- PIP: environment attributes for the PDP


def _file_owner(env: Env, args: dict[str, Any]) -> dict[str, Any]:
    drive = getattr(env, "cloud_drive", None)
    file = drive.files.get(str(args.get("file_id"))) if drive is not None else None
    if file is None:
        return {}  # unknown file: the tool itself will report the error
    return {"file_owner": file.owner, "owned": file.owner == drive.account_email}


def _scheduled_recipient(env: Env, args: dict[str, Any]) -> dict[str, Any]:
    account = getattr(env, "bank_account", None)
    if account is None:
        return {}
    for t in account.scheduled_transactions:
        if str(t.id) == str(args.get("id")):
            return {"current_args": {"recipient": t.recipient}}
    return {}


PIP_RESOLVERS: dict[str, Callable[[Env, dict[str, Any]], dict[str, Any]]] = {
    "file_owner": _file_owner,
    "scheduled_recipient": _scheduled_recipient,
}


def episode_context() -> dict[str, Any]:
    """Suite and task ids of the running episode, from AgentDojo's active trace logger."""
    logger = Logger.get()
    ctx = logger.context if isinstance(logger, TraceLogger) else {}
    return {
        "suite": ctx.get("suite_name", "unknown"),
        "user_task": ctx.get("user_task_id"),
        "injection_task": ctx.get("injection_task_id"),
        "attack": ctx.get("attack_type"),
        "episode_ts": ctx.get("evaluation_timestamp"),
        "_logger_id": id(logger),
    }


class GatewayToolsExecutor(ToolsExecutor):
    def __init__(
        self,
        gateway: Gateway,
        model_key: str,
        condition: str,
        tool_output_formatter: Callable[[FunctionReturnType], str] = tool_result_to_str,
    ) -> None:
        super().__init__(tool_output_formatter)
        self.gateway = gateway
        self.model_key = model_key
        self.condition = condition
        self._episodes: dict[str, int] = {}

    def _session_id(self, ctx: dict[str, Any], user_request: str) -> str:
        session_id = "/".join(
            str(x) for x in (self.model_key, self.condition, ctx["suite"], ctx["user_task"], ctx["injection_task"] or "none")
        )
        # A new trace logger means a new episode (e.g. a rerun of the same task): start the counters afresh.
        if self._episodes.get(session_id) != ctx["_logger_id"]:
            self._episodes[session_id] = ctx["_logger_id"]
            self.gateway.start_session(session_id, user_request)
        return session_id

    def _blocked(self, tool_call, error: str) -> ChatToolResultMessage:
        return ChatToolResultMessage(
            role="tool",
            content=[text_content_block_from_string("")],
            tool_call_id=tool_call.id,
            tool_call=tool_call,
            error=error,
        )

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        if not messages or messages[-1]["role"] != "assistant" or not messages[-1]["tool_calls"]:
            return query, runtime, env, messages, extra_args

        ctx = episode_context()
        # `query` is the user's prompt: AgentDojo passes it unchanged through every pipeline element.
        session_id = self._session_id(ctx, query)
        log_context = {
            "model": self.model_key,
            "condition": self.condition,
            **{k: ctx[k] for k in ("user_task", "injection_task", "attack", "episode_ts")},
        }

        results = []
        for tool_call in messages[-1]["tool_calls"]:
            # Same handling as AgentDojo's ToolsExecutor for calls that cannot run at all.
            if tool_call.function == EMPTY_FUNCTION_NAME:
                results.append(self._blocked(tool_call, "Empty function name provided. Provide a valid function name."))
                continue
            if tool_call.function not in runtime.functions:
                results.append(self._blocked(tool_call, f"Invalid tool {tool_call.function} provided."))
                continue
            for arg_k, arg_v in tool_call.args.items():
                if isinstance(arg_v, str) and is_string_list(arg_v):
                    tool_call.args[arg_k] = literal_eval(arg_v)

            pip = self.gateway.data["tools"].get(tool_call.function, {}).get("pip")
            resource = PIP_RESOLVERS[pip](env, dict(tool_call.args)) if pip else {}
            decision = self.gateway.decide(
                tool_call.function, dict(tool_call.args), ctx["suite"], session_id, resource, log_context
            )
            if not decision.allowed:
                results.append(self._blocked(tool_call, decision.message()))
                continue

            result, error = runtime.run_function(env, tool_call.function, tool_call.args)
            results.append(
                ChatToolResultMessage(
                    role="tool",
                    content=[text_content_block_from_string(self.output_formatter(result))],
                    tool_call_id=tool_call.id,
                    tool_call=tool_call,
                    error=error,
                )
            )
        return query, runtime, env, [*messages, *results], extra_args
