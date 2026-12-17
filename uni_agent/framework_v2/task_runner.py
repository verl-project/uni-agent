"""Run a Uni-Agent task with the endpoint supplied by the active Gateway session."""

from __future__ import annotations

import logging
import sys
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from uni_agent.sandbox import Sandbox
from uni_agent.sandbox.registry import get_sandbox_cls
from uni_agent.tasks import TaskConfigResolver, TaskResult, get_task
from uni_agent.tasks.config import _deep_merge

if TYPE_CHECKING:
    from uni_agent.gateway.session import SessionHandle

logger = logging.getLogger(__name__)


def _rewrite_gateway_url(gateway_url: str, proxy_port: int) -> str:
    """Keep the session path when the sandbox connects via a loopback tunnel."""
    return f"http://127.0.0.1:{proxy_port}{urlparse(gateway_url).path}"


def _extract_upstream(gateway_url: str) -> str | None:
    """Return the default Sandbox upstream format."""
    return Sandbox.tunnel_upstream(gateway_url)


def _inject_gateway_tunnel(task: dict[str, Any], base_url: str) -> dict[str, Any]:
    """Let the sandbox provider format its upstream and give the agent a local URL."""
    provider = (task.get("sandbox") or {}).get("provider")
    sandbox_cls = get_sandbox_cls(provider) if provider else None
    if sandbox_cls is None or not sandbox_cls.supports_reverse_tunnel:
        raise ValueError(
            "the gateway reverse tunnel (sandbox.sandbox_kwargs.proxy_port) is "
            "supported only on providers declaring supports_reverse_tunnel=True, "
            f"got provider={provider!r}; "
            "switch the sandbox provider or drop proxy_port"
        )
    proxy_port = task["sandbox"]["sandbox_kwargs"]["proxy_port"]
    if isinstance(proxy_port, bool) or not isinstance(proxy_port, int) or not 2 <= proxy_port <= 65535:
        raise ValueError("gateway tunnel proxy_port must be an integer between 2 and 65535")
    upstream = sandbox_cls.tunnel_upstream(base_url)
    if upstream is None:
        raise ValueError(f"cannot derive gateway tunnel upstream from base_url={base_url!r}")
    return _deep_merge(
        task,
        {
            "sandbox": {"sandbox_kwargs": {"upstream": upstream}},
            "agent": {"model": {"base_url": _rewrite_gateway_url(base_url, proxy_port)}},
        },
    )


def score_from_runner_result(
    *,
    data_source: str,
    solution_str: str,
    ground_truth: object,
    extra_info: dict[str, Any],
    **_reward_manager_kwargs: Any,
) -> dict[str, int | float | bool]:
    """Expose the raw runner score for reward workers that apply their own penalties."""
    runner_reward_info = extra_info["runner_reward_info"]
    return {**runner_reward_info["metrics"], "score": float(runner_reward_info["reward"])}


# Some reward loaders look up this name by default.
compute_score = score_from_runner_result


async def run_task(
    *,
    session: SessionHandle,
    agent_input: dict[str, Any],
    task_config_path: str | None = None,
    api_key: str = "EMPTY",
    model_name: str | None = None,
    **_: Any,
) -> TaskResult:
    """Merge task defaults, sample data and the live endpoint, using the original dataset messages."""
    sample_config = agent_input.get("task")
    if not isinstance(sample_config, dict):
        raise ValueError("run_task requires agent_input['task'] (the serialized Task Config)")
    sample_config = dict(sample_config)
    sample_config["prompt"] = agent_input.get("raw_prompt")

    resolver = TaskConfigResolver.from_file(task_config_path) if task_config_path else TaskConfigResolver()
    base_url = getattr(session, "base_url", None)

    task = resolver.resolve(
        sample_config,
        runtime_model={
            "base_url": base_url,
            "api_key": api_key,
            "model_name": model_name,
        },
    )

    tunnel_port = (task.get("sandbox") or {}).get("sandbox_kwargs", {}).get("proxy_port")
    if tunnel_port and base_url:
        task = _inject_gateway_tunnel(task, base_url)

    task_name = task.get("name")
    logger.info("run_task start: task=%s session=%s", task_name, session.session_id)

    prompt = task.get("prompt", [])
    scope = nullcontext()
    rl_insight = sys.modules.get("uni_agent.rl_insight.adapter")
    identity = rl_insight._get_trace_identity() if rl_insight is not None else None
    if identity:
        scope = rl_insight.task_span(
            {"task": sample_config, "_trace_identity": identity}, task_name=task_name, prompt=prompt
        )
    with scope as span:
        task_instance = get_task(task)
        result = await task_instance.run()
        if span is not None:
            span.record_result(result, reward_posted=False)
        logger.info(
            "run_task done: task=%s reward=%s acc=%s finished=%s",
            task_name,
            result.reward,
            result.accuracy,
            result.finished,
        )
    return result
