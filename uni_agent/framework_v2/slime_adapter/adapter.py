"""Single-policy adapter for slime's per-sample custom generation callback."""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Callable
from copy import copy
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import numpy as np
import torch

from ..base import EpisodeRequest
from ..executor import EpisodeExecutor

if TYPE_CHECKING:
    from slime.utils.types import Sample

    from uni_agent.gateway.session import Trajectory

logger = logging.getLogger(__name__)
_PROCESSOR_PROMPT_KEYS = frozenset({"input_ids", "attention_mask", "mm_token_type_ids"})


class SlimeRolloutAdapter:
    def __init__(
        self,
        episode_runner: EpisodeExecutor,
        *,
        decode: Callable[[list[int]], str],
        processor: Any | None = None,
        score_centering_top_k: int = 0,
        use_rollout_routing_replay: bool = False,
    ) -> None:
        self.episode_runner = episode_runner
        self.decode = decode
        self.processor = processor
        self.score_centering_top_k = score_centering_top_k
        self.use_rollout_routing_replay = use_rollout_routing_replay

    async def generate(
        self, sample: Sample, sampling_params: dict[str, object], *, evaluation: bool = False
    ) -> list[Sample]:
        """Return one list per episode so single- and multi-chain samples batch together."""
        request = self._build_request(sample, sampling_params, evaluation=evaluation)
        group = sample.group_index if sample.group_index is not None else sample.index
        session_id = f"{group}_{sample.index}_{uuid4().hex[:8]}"
        try:
            episode = await self.episode_runner.run_episode(request, session_id=session_id)
        except NotImplementedError:
            raise
        except Exception as exc:
            logger.exception("slime episode %s failed", session_id)
            return [self._failed_sample(sample, reason=f"{type(exc).__name__}: {exc}", evaluation=evaluation)]

        trajectories = episode.trajectories
        if not trajectories:
            return [self._failed_sample(sample, reason="empty trajectories", evaluation=evaluation)]
        if evaluation and len(trajectories) > 1:
            # Slime counts each returned sample separately in evaluation metrics; keep the longest/latest chain.
            trajectories = [
                max(reversed(trajectories), key=lambda t: (sum(t.response_mask), len(t.response_ids), t.num_turns))
            ]
        elif len(trajectories) > 1 and any(t.reward_score is None for t in trajectories):
            raise ValueError("multi-chain slime rollouts need an episode reward before fan-out")
        # Decoding a long final chain is CPU work; keep it off slime's shared event loop.
        return [
            await asyncio.to_thread(self._build_sample, sample, trajectory, evaluation=evaluation)
            for trajectory in trajectories
        ]

    def _build_request(
        self, sample: Sample, sampling_params: dict[str, object], *, evaluation: bool = False
    ) -> EpisodeRequest:
        if sample.response_length:
            raise NotImplementedError("slime adapter cannot resume a closed token-only partial sample")
        row = sample.metadata or {}
        agent_input = row.get("agent_input")
        if agent_input is None:
            prompt = row.get("raw_prompt", sample.prompt)
            if not isinstance(prompt, list):
                raise ValueError("provide the original message list in sample.metadata['raw_prompt'] or sample.prompt")
            agent_input = {**(row.get("tools_kwargs") or {}), "raw_prompt": prompt}
        params = dict(sampling_params, logprobs=True)
        if "max_new_tokens" in params:
            params["max_tokens"] = params.pop("max_new_tokens")
        if not evaluation and params.get("top_p", 1.0) != 1.0:
            raise NotImplementedError("slime adapter requires top_p == 1.0 for training")
        if self.score_centering_top_k > 0 and not evaluation:
            from slime.utils.score_centering import score_centering_request

            temp = params.get("temperature", 1.0)
            if temp is None:
                raise ValueError("Score centering requires stochastic sampling (temperature > 0).")
            score_centering_request(
                SimpleNamespace(
                    use_score_centering=True,
                    score_centering_top_k=self.score_centering_top_k,
                    rollout_temperature=temp,
                    rollout_top_p=1.0,
                ),
                params,
            )
            params["topk_log_probs"] = self.score_centering_top_k
        return EpisodeRequest(
            agent_input=dict(agent_input),
            sampling_params=params,
            apply_chat_template_kwargs=row.get("apply_chat_template_kwargs"),
            mm_processor_kwargs=row.get("mm_processor_kwargs"),
        )

    def _build_sample(self, original: Sample, trajectory: Trajectory, *, evaluation: bool = False) -> Sample:
        sample = copy(original)
        sample.rollout_id = original.rollout_id if original.rollout_id is not None else original.index
        sample.tokens = trajectory.prompt_ids + trajectory.response_ids
        sample.response = self.decode(trajectory.response_ids)
        sample.response_length = len(trajectory.response_ids)
        sample.loss_mask = list(trajectory.response_mask)
        sample.rollout_log_probs = list(trajectory.response_logprobs or [])
        sample.reward = trajectory.reward_score
        truncated = trajectory.extra_fields.get("materialization_reason") == "max_trajectory_length"
        sample.status = sample.Status.TRUNCATED if truncated else sample.Status.COMPLETED

        mm_data = {k: v for k, v in (trajectory.multi_modal_data or {}).items() if v}
        sample.multimodal_inputs = mm_data or None
        sample.multimodal_train_inputs = (
            self._build_multimodal_train_inputs(mm_data, trajectory.extra_fields.get("mm_processor_kwargs"))
            if mm_data
            else None
        )

        if self.score_centering_top_k > 0 and not evaluation and trajectory.response_topk_ids is not None:
            sample.rollout_topk_token_ids = np.asarray(trajectory.response_topk_ids, dtype=np.int32)
            sample.rollout_topk_log_probs = np.asarray(trajectory.response_topk_log_probs, dtype=np.float32)

        if self.use_rollout_routing_replay and trajectory.routed_experts is not None:
            experts = np.asarray(trajectory.routed_experts, dtype=np.int32)
            expected_rows = max(0, len(sample.tokens) - 1)
            if len(experts) < expected_rows:
                pad = np.zeros((expected_rows - len(experts), *experts.shape[1:]), dtype=experts.dtype)
                experts = np.concatenate((experts, pad), axis=0)
            else:
                experts = experts[:expected_rows]
            sample.rollout_routed_experts = torch.from_numpy(experts.copy())

        min_v = trajectory.extra_fields.get("min_global_steps")
        max_v = trajectory.extra_fields.get("max_global_steps")
        if min_v is not None:
            sample.weight_versions = [str(min_v)] if max_v in (None, min_v) else [str(min_v), str(max_v)]

        sample.metadata = {
            **(original.metadata or {}),
            "uni_agent": {
                "chain_id": trajectory.chain_id,
                "finished": trajectory.finished,
                "num_turns": trajectory.num_turns,
                "reward_metrics": dict(trajectory.reward_metrics),
                "extra_fields": dict(trajectory.extra_fields),
            },
        }
        return sample

    def _failed_sample(self, original: Sample, *, reason: str, evaluation: bool) -> Sample:
        sample = copy(original)
        sample.rollout_id = original.rollout_id if original.rollout_id is not None else original.index
        sample.tokens = [0, 0]
        sample.response = ""
        sample.response_length = 1
        sample.loss_mask = [0]
        sample.rollout_log_probs = [0.0]
        sample.reward = 0.0
        sample.remove_sample = True
        sample.multimodal_inputs = None
        sample.multimodal_train_inputs = None
        sample.rollout_routed_experts = None
        if self.score_centering_top_k > 0 and not evaluation:
            k = self.score_centering_top_k
            sample.rollout_topk_token_ids = np.arange(k, dtype=np.int32).reshape(1, k)
            sample.rollout_topk_log_probs = np.full((1, k), -math.log(k), dtype=np.float32)
        sample.status = sample.Status.FAILED if evaluation else sample.Status.ABORTED
        sample.metadata = {
            **(original.metadata or {}),
            "uni_agent": {"finished": False, "num_turns": 0, "error": reason},
        }
        return sample

    def _build_multimodal_train_inputs(
        self,
        multi_modal_data: dict[str, Any],
        mm_processor_kwargs: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        if self.processor is None:
            raise RuntimeError("Multimodal trajectory requires a processor on SlimeRolloutAdapter")
        from slime.utils.processing_utils import build_processor_kwargs

        inputs: dict[str, Any] = {k: v for k, v in (mm_processor_kwargs or {}).items() if k != "return_tensors"}
        placeholders: list[str] = []
        if images := multi_modal_data.get("images"):
            inputs["images"] = images
            if token := getattr(self.processor, "image_token", None):
                placeholders.extend([token] * len(images))
        if videos := multi_modal_data.get("videos"):
            if isinstance(videos[0], tuple):
                video_values, video_metadata = zip(*videos, strict=False)
                inputs["videos"] = list(video_values)
                inputs.setdefault("video_metadata", list(video_metadata))
                inputs.setdefault("do_sample_frames", False)
            else:
                inputs["videos"] = videos
            if token := getattr(self.processor, "video_token", None):
                placeholders.extend([token] * len(videos))
        processor_output = self.processor(text="".join(placeholders), **build_processor_kwargs(inputs))
        return {k: v for k, v in processor_output.items() if k not in _PROCESSOR_PROMPT_KEYS} or None
