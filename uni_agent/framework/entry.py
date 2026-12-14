"""Factory entry + trainer-facing adapter for the agent framework stack.

`build_gateway_manager` owns gateway-universal wiring (driver-side); the trainer
adapter creates the manager and injects it so the framework only handles its own
agent runner, reward dispatch, and framework-specific config fields.

`AgentFrameworkRolloutAdapter` satisfies the trainer's
`agent_loop_manager_class` extension-point contract; recipes wire it in via
yaml without authoring per-recipe glue:

    actor_rollout_ref.rollout.agent.agent_loop_manager_class:
        uni_agent.framework.entry.AgentFrameworkRolloutAdapter
"""

from __future__ import annotations

from collections.abc import Sequence

import ray
from omegaconf import OmegaConf
from tensordict import TensorDict

from uni_agent.framework.base import AgentFramework
from uni_agent.gateway.config import GatewayActorConfig
from uni_agent.gateway.manager import GatewayManager
from uni_agent.rl_insight.adapter import init_rollout_trace_config
from verl.utils import tensordict_utils as tu
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.import_utils import load_class_from_fqn
from verl.utils.transferqueue_utils import tq
from verl.workers.config import HFModelConfig, RolloutConfig

_DEFAULT_FRAMEWORK_CLASS = "uni_agent.framework.framework.GatewayAgentFramework"

# Upper bound on actor construction. Exceeding it means construction is stuck.
_FRAMEWORK_READY_TIMEOUT_SECONDS = 600.0


def _resolve_num_workers(config) -> int:
    """Return the configured number of `AgentFrameworkWorker` actors (default 1)."""
    raw = OmegaConf.select(config, "actor_rollout_ref.rollout.custom.agent_framework.num_workers", default=1)
    if raw is None:
        return 1
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise ValueError(f"agent_framework.num_workers must be a positive integer, got {raw!r}")
    return raw


def _worker_config_for_shard(config, *, worker_index: int, num_workers: int):
    """Return a per-worker config with runner `max_concurrent_sessions` divided across shards."""
    if num_workers <= 1:
        return config

    container = OmegaConf.to_container(config, resolve=False)
    shard_cfg = OmegaConf.create(container)
    runners = OmegaConf.select(
        shard_cfg,
        "actor_rollout_ref.rollout.custom.agent_framework.agent_runners",
        default=None,
    )
    if runners is not None:
        for runner_cfg in runners.values():
            if runner_cfg is None or "max_concurrent_sessions" not in runner_cfg:
                continue
            cap = int(runner_cfg.get("max_concurrent_sessions") or 0)
            if cap > 0:
                q, r = divmod(cap, num_workers)
                runner_cfg["max_concurrent_sessions"] = max(1, q + (1 if worker_index < r else 0))
    return shard_cfg


def _split_prompts(prompts, num_workers: int) -> list:
    """Partition `prompts` into up to `num_workers` balanced non-empty chunks."""
    if num_workers <= 1:
        return [prompts]
    n = len(prompts)
    if n <= 1:
        return [prompts]
    k = min(num_workers, n)
    q, r = divmod(n, k)
    chunks = []
    start = 0
    is_td = isinstance(prompts, TensorDict)
    for i in range(k):
        end = start + q + (1 if i < r else 0)
        if is_td:
            chunks.append(tu.index_select_tensor_dict(prompts, list(range(start, end))))
        else:
            chunks.append(prompts[start:end])
        start = end
    return chunks


def _wait_until_framework_ready(framework_worker, timeout: float = _FRAMEWORK_READY_TIMEOUT_SECONDS) -> None:
    """Block until the framework actor(s) finish constructing.

    ``.remote()`` returns a handle without waiting for ``__init__``, so a failure
    there leaves a dead actor behind and nothing downstream would ever look. The
    resulting ``ActorDiedError`` carries the original exception and traceback.
    """
    is_seq = isinstance(framework_worker, Sequence)
    refs = [w.ready.remote() for w in framework_worker] if is_seq else framework_worker.ready.remote()
    try:
        ray.get(refs, timeout=timeout)
    except ray.exceptions.GetTimeoutError as exc:
        raise RuntimeError(
            f"AgentFrameworkWorker did not finish initializing within {timeout}s; "
            "check the actor log for what construction is stuck on"
        ) from exc


def build_gateway_manager(*, config, llm_client) -> GatewayManager:
    """Spawn the gateway actor pool (driver-side, driver-owned) and return its manager."""
    # TODO(phase-b): switch this to actor_rollout_ref.rollout.agent_framework.*
    data_cfg = config.data
    model_cfg = config.actor_rollout_ref.model
    rollout_cfg = config.actor_rollout_ref.rollout
    af_cfg = rollout_cfg.custom.agent_framework

    apply_chat_template_kwargs = data_cfg.get("apply_chat_template_kwargs", {})
    mm_processor_kwargs = data_cfg.get("mm_processor_kwargs", {})
    allowed_sampling_keys = af_cfg.get("allowed_request_sampling_param_keys")
    if allowed_sampling_keys is not None:
        if not isinstance(allowed_sampling_keys, list | tuple) and not OmegaConf.is_list(allowed_sampling_keys):
            raise ValueError("allowed_request_sampling_param_keys must be a list of strings or null")
        if any(not isinstance(key, str) for key in allowed_sampling_keys):
            raise ValueError("allowed_request_sampling_param_keys must be a list of strings or null")
        allowed_sampling_keys = set(allowed_sampling_keys)

    # Match AgentLoopWorker pattern: self-load tokenizer/processor via HFModelConfig.
    rollout_config: RolloutConfig = omega_conf_to_dataclass(rollout_cfg)
    model_config: HFModelConfig = omega_conf_to_dataclass(model_cfg)
    gateway_actor_config = GatewayActorConfig(
        tokenizer=model_config.tokenizer,
        processor=model_config.processor,
        tool_parser_name=rollout_config.multi_turn.format,
        rollout_backend=rollout_config.name,
        enable_tool_parser_cache=af_cfg.get("enable_tool_parser_cache", True),
        hf_model_type=getattr(model_config.hf_config, "model_type", None),
        apply_chat_template_kwargs=dict(apply_chat_template_kwargs),
        mm_processor_kwargs=dict(mm_processor_kwargs),
        prompt_length=rollout_config.prompt_length,
        response_length=rollout_config.response_length,
        enable_last_assistant_rollback=af_cfg.get("enable_last_assistant_rollback", True),
        allowed_request_sampling_param_keys=allowed_sampling_keys,
        coalesce_reserved_exact_requests=af_cfg.get("coalesce_reserved_exact_requests", True),
        use_tree_trajectory_manager=af_cfg.get("use_tree_trajectory_manager", False),
    )

    return GatewayManager(
        llm_client=llm_client,
        gateway_count=int(af_cfg["gateway_count"]),
        gateway_actor_config=gateway_actor_config,
    )


def build_agent_framework(
    *,
    config,
    gateway_manager,
    reward_loop_worker_handles=None,
) -> AgentFramework:
    """Wire the configured framework subclass over an injected gateway manager."""
    # TODO(phase-b): switch this to actor_rollout_ref.rollout.agent_framework.*
    af_cfg = OmegaConf.select(config, "actor_rollout_ref.rollout.custom.agent_framework", default={}) or {}
    model_config: HFModelConfig = omega_conf_to_dataclass(config.actor_rollout_ref.model)

    framework_cls = load_class_from_fqn(str(af_cfg.get("framework_class_fqn", _DEFAULT_FRAMEWORK_CLASS)))
    return framework_cls.from_config(
        config=config,
        gateway_manager=gateway_manager,
        processor=model_config.processor,
        reward_loop_worker_handles=reward_loop_worker_handles,
    )


@ray.remote
class AgentFrameworkWorker:
    """Ray actor host: initializes TQ in this process and owns one AgentFramework.

    Construction is synchronous (no async setup round-trip); the gateway manager
    is created driver-side and injected so its actors are not owned by this worker.
    """

    def __init__(self, *, config, gateway_manager, reward_loop_worker_handles=None) -> None:
        tq.init()
        init_rollout_trace_config(config)
        self.framework = build_agent_framework(
            config=config,
            gateway_manager=gateway_manager,
            reward_loop_worker_handles=reward_loop_worker_handles,
        )

    async def generate_sequences(self, prompts) -> None:
        await self.framework.generate_sequences(prompts)

    def ready(self) -> None:
        """No-op readiness probe: answering it proves ``__init__`` completed."""
        return None


class AgentFrameworkRolloutAdapter:
    """Trainer-facing adapter satisfying the `agent_loop_manager_class` contract.

    Holds zero recipe-specific logic; every agent-framework recipe wires the
    same class in yaml. The adapter owns the gateway manager (driver-side) and
    injects it into the framework worker.
    """

    def __init__(self) -> None:
        self.framework_worker = None
        self.framework_workers: list = []
        self._next_worker_idx: int = 0
        # Driver-owned so the gateway actors outlive the framework worker; also
        # the handle through which teardown can be driven once a call site exists.
        self.gateway_manager = None

    @classmethod
    def create(
        cls,
        *,
        config,
        llm_client,
        teacher_client=None,
        reward_loop_worker_handles=None,
        **_,
    ) -> AgentFrameworkRolloutAdapter:
        if teacher_client is not None:
            raise ValueError(
                "AgentFrameworkRolloutAdapter does not support teacher_client yet; "
                "disable teacher policy/distillation or use an AgentLoopManager that supports it."
            )

        num_workers = _resolve_num_workers(config)
        gateway_manager = build_gateway_manager(config=config, llm_client=llm_client)

        if num_workers == 1:
            framework_workers = [
                AgentFrameworkWorker.remote(
                    config=config,
                    gateway_manager=gateway_manager,
                    reward_loop_worker_handles=reward_loop_worker_handles,
                )
            ]
            # A handle says nothing about whether construction succeeded, and nothing
            # downstream notices if it did not, so wait for it here.
            _wait_until_framework_ready(framework_workers[0])
        else:
            gw_count = getattr(gateway_manager, "gateway_count", 0)
            framework_workers = []
            for idx in range(num_workers):
                worker_cfg = _worker_config_for_shard(config, worker_index=idx, num_workers=num_workers)
                if hasattr(gateway_manager, "with_selection_offset") and gw_count > 0:
                    worker_gw = gateway_manager.with_selection_offset(idx * gw_count // num_workers)
                else:
                    worker_gw = gateway_manager
                framework_workers.append(
                    AgentFrameworkWorker.options(scheduling_strategy="SPREAD").remote(
                        config=worker_cfg,
                        gateway_manager=worker_gw,
                        reward_loop_worker_handles=reward_loop_worker_handles,
                    )
                )
            _wait_until_framework_ready(framework_workers)

        instance = cls()
        instance.framework_workers = framework_workers
        instance.framework_worker = framework_workers[0]
        instance.gateway_manager = gateway_manager
        return instance

    def _dispatch_generate_sequences(self, prompts) -> list:
        workers = self.framework_workers or ([self.framework_worker] if self.framework_worker is not None else [])
        if not workers:
            raise RuntimeError("framework must be initialized before generate_sequences")

        chunks = _split_prompts(prompts, len(workers))
        num_workers = len(workers)
        start_idx = self._next_worker_idx % num_workers
        refs = []
        for i, chunk in enumerate(chunks):
            worker = workers[(start_idx + i) % num_workers]
            refs.append(worker.generate_sequences.remote(chunk))
        self._next_worker_idx = (start_idx + len(chunks)) % num_workers
        return refs

    def generate_sequences(self, prompts) -> None:
        """Submit a TQ batch generation task without waiting for rollout results."""
        self._dispatch_generate_sequences(prompts)
        return None

    def generate_sequences_and_wait(self, prompts) -> None:
        """Blocking variant of :meth:`generate_sequences` for standalone (non-trainer) runs.

        :meth:`generate_sequences` is fire-and-forget (the trainer consumes TQ asynchronously
        via its ReplayBuffer); this awaits the framework worker(s) so the caller knows every
        session's trajectory has landed in TQ, and re-raises any worker-side error.
        """
        refs = self._dispatch_generate_sequences(prompts)
        ray.get(refs[0] if len(refs) == 1 else refs)
        return None
