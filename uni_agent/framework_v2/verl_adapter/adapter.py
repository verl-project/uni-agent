"""Trainer-facing verl adapter implementing the AgentLoopManager contract."""

from __future__ import annotations

from uuid import uuid4

import ray
from omegaconf import OmegaConf

from uni_agent.gateway.config import GatewayActorConfig
from uni_agent.gateway.manager import GatewayManager
from verl.utils.misc.config import omega_conf_to_dataclass

from .worker import VerlRolloutWorker


class VerlRolloutAdapter:
    """verl calls create once, then dispatches batches to persistent workers."""

    agent_loop_workers_class = ray.remote(VerlRolloutWorker)

    def __init__(self, config, llm_client, teacher_client=None, reward_loop_worker_handles=None):
        if teacher_client is not None:
            raise ValueError("VerlRolloutAdapter does not support teacher_client")
        self.config = config
        self.rollout_config = config.actor_rollout_ref.rollout
        self.llm_client = llm_client
        self.reward_loop_worker_handles = reward_loop_worker_handles
        self.gateway_manager = None
        self.agent_loop_workers = []
        self._next_worker = 0
        settings = self.config.get("agent_framework") or {}
        self.max_concurrent_sessions = int(settings.get("max_concurrent_sessions") or 0)
        if self.max_concurrent_sessions < 0:
            raise ValueError(f"max_concurrent_sessions must be non-negative, got {self.max_concurrent_sessions}")
        self.max_failed_session_ratio = float(settings.get("max_failed_session_ratio") or 0.0)
        if not 0.0 <= self.max_failed_session_ratio <= 1.0:
            raise ValueError(f"max_failed_session_ratio must be between 0 and 1, got {self.max_failed_session_ratio}")

    @classmethod
    def create(cls, *args, **kwargs) -> VerlRolloutAdapter:
        instance = cls(*args, **kwargs)
        instance._init_gateway_manager()
        instance._init_agent_loop_workers()
        return instance

    def _init_gateway_manager(self) -> None:
        settings = self.config.get("agent_framework") or {}
        data_cfg = self.config.get("data") or {}
        apply_chat_template_kwargs = data_cfg.get("apply_chat_template_kwargs") or {}
        if OmegaConf.is_config(apply_chat_template_kwargs):
            apply_chat_template_kwargs = OmegaConf.to_container(apply_chat_template_kwargs, resolve=True)
        mm_processor_kwargs = data_cfg.get("mm_processor_kwargs") or {}
        if OmegaConf.is_config(mm_processor_kwargs):
            mm_processor_kwargs = OmegaConf.to_container(mm_processor_kwargs, resolve=True)

        allowed_sampling_keys = settings.get("allowed_request_sampling_param_keys")
        if allowed_sampling_keys is not None:
            if OmegaConf.is_list(allowed_sampling_keys):
                allowed_sampling_keys = OmegaConf.to_container(allowed_sampling_keys, resolve=True)
            if not isinstance(allowed_sampling_keys, list | tuple | set | frozenset) or any(
                not isinstance(key, str) for key in allowed_sampling_keys
            ):
                raise ValueError("allowed_request_sampling_param_keys must be a list of strings or null")
            allowed_sampling_keys = set(allowed_sampling_keys)

        model = omega_conf_to_dataclass(self.config.actor_rollout_ref.model)
        rollout = omega_conf_to_dataclass(self.rollout_config)
        gateway_config = GatewayActorConfig(
            tokenizer=model.tokenizer,
            processor=model.processor,
            hf_model_type=getattr(model.hf_config, "model_type", None),
            tool_parser_name=rollout.multi_turn.format,
            rollout_backend=rollout.name,
            enable_tool_parser_cache=settings.get("enable_tool_parser_cache", True),
            apply_chat_template_kwargs=dict(apply_chat_template_kwargs),
            mm_processor_kwargs=dict(mm_processor_kwargs),
            prompt_length=rollout.prompt_length,
            response_length=rollout.response_length,
            enable_last_assistant_rollback=settings.get("enable_last_assistant_rollback", True),
            allowed_request_sampling_param_keys=allowed_sampling_keys,
            coalesce_reserved_exact_requests=settings.get("coalesce_reserved_exact_requests", True),
            use_tree_trajectory_manager=settings.get("use_tree_trajectory_manager", False),
        )
        self.gateway_manager = ray.remote(GatewayManager).remote(
            llm_client=self.llm_client,
            gateway_count=int(settings.get("gateway_count", 1)),
            gateway_actor_config=gateway_config,
        )

    def _init_agent_loop_workers(self) -> None:
        self.agent_loop_workers = []
        self._next_worker = 0
        num_workers = int(self.rollout_config.agent.num_workers)
        if self.max_concurrent_sessions > 0:
            num_workers = min(num_workers, self.max_concurrent_sessions)
            base, rem = divmod(self.max_concurrent_sessions, num_workers)
            worker_caps = [base + (1 if i < rem else 0) for i in range(num_workers)]
        else:
            worker_caps = [0] * num_workers

        node_ids = [node["NodeID"] for node in ray.nodes() if node["Alive"] and node["Resources"].get("CPU", 0) > 0]
        if not node_ids:
            raise RuntimeError("No alive CPU nodes available for VerlRolloutWorker placement")
        for i in range(num_workers):
            node_id = node_ids[i % len(node_ids)]
            self.agent_loop_workers.append(
                self.agent_loop_workers_class.options(
                    name=f"agent_loop_worker_{i}_{uuid4().hex[:8]}",
                    scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                        node_id=node_id, soft=True
                    ),
                ).remote(
                    config=self.config,
                    gateway_manager=self.gateway_manager,
                    reward_loop_worker_handles=self.reward_loop_worker_handles,
                    max_concurrent_sessions=worker_caps[i],
                    max_failed_session_ratio=self.max_failed_session_ratio,
                )
            )
        actors = (self.gateway_manager, *self.agent_loop_workers)
        ray.get([actor.__ray_ready__.remote() for actor in actors], timeout=600)

    def generate_sequences(self, prompts) -> None:
        """Dispatch prompts to workers without blocking on rollout, matching AgentLoopManagerTQ."""
        chunks = prompts.chunk(len(self.agent_loop_workers))
        refs = []
        for chunk in chunks:
            worker = self.agent_loop_workers[self._next_worker]
            refs.append(worker.generate_sequences.remote(chunk))
            self._next_worker = (self._next_worker + 1) % len(self.agent_loop_workers)
        ray.get(refs)
