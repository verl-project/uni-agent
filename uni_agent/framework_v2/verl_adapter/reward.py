"""Translate a finalized episode into one verl RewardLoopWorker call and broadcast scores."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

import numpy as np
import torch
from tensordict import TensorDict

from verl.protocol import DataProto

from ..base import EpisodeRequest, EpisodeResult

if TYPE_CHECKING:
    from .worker import VerlSession


class RewardClient:
    def __init__(self, workers, *, custom_reward: bool):
        self.workers = list(workers)
        self.custom_reward = custom_reward

    async def score(self, source: VerlSession, request: EpisodeRequest, episode: EpisodeResult) -> str | None:
        """Apply RewardLoopWorker or runner reward to all trajectories and return the reward source."""
        result = episode.task_result
        reward_info = {
            "reward": result.reward,
            "metrics": {} if result.accuracy is None else {"acc": result.accuracy},
            "reward_context": dict(result.extra_info),
        }
        reward_source = "agent_runner" if result.reward is not None else None

        if self.workers and (self.custom_reward or result.reward is None):
            score, metrics = await self._compute_worker_score(source, request, episode, reward_info)
            for t in episode.trajectories:
                t.reward_score = score
                t.reward_metrics = dict(metrics)
            reward_source = "reward_loop_worker"

        for t in episode.trajectories:
            t.extra_fields = {**t.extra_fields, "runner_reward_info": reward_info}
        return reward_source

    async def _compute_worker_score(
        self, source: VerlSession, request: EpisodeRequest, episode: EpisodeResult, reward_info: dict
    ) -> tuple[float, dict]:
        final = episode.trajectories[-1]
        prompt = torch.tensor([final.prompt_ids], dtype=torch.long)
        response = torch.tensor([final.response_ids], dtype=torch.long)
        ids = torch.cat([prompt, response], dim=1)
        batch = TensorDict(
            {"prompts": prompt, "responses": response, "input_ids": ids, "attention_mask": torch.ones_like(ids)},
            batch_size=1,
        )
        row = source.sample_fields
        fields = {k: row[k] for k in ("data_source", "reward_model", "extra_info", "agent_name") if k in row}
        fields["raw_prompt"] = row.get("raw_prompt", request.agent_input.get("raw_prompt"))
        fields["tools_kwargs"] = dict(row.get("tools_kwargs") or {})
        if fields.get("reward_model") is None:
            fields["reward_model"] = {"ground_truth": None}
        fields["extra_info"] = {**(fields.get("extra_info") or {}), "runner_reward_info": reward_info}
        non_tensors = {k: np.array([v], dtype=object) for k, v in fields.items()}
        non_tensors["__num_turns__"] = np.array([final.num_turns])

        scores = await random.choice(self.workers).compute_score.remote(
            DataProto(batch=batch, non_tensor_batch=non_tensors)
        )
        return float(scores["reward_score"]), dict(scores.get("reward_extra_info") or {})
