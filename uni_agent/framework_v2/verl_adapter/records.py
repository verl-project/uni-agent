"""verl-specific tensor layout for one TransferQueue session write."""

from __future__ import annotations

import inspect
from typing import Any

import torch
from tensordict import TensorDict

from uni_agent.gateway.session import Trajectory
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.model import compute_position_id_with_mask
from verl.utils.tokenizer import (
    build_multimodal_processor_inputs,
    collapse_vision_tokens,
    get_processor_token_id,
)

_NESTED_SEQUENCE_FIELDS = {
    "prompts",
    "responses",
    "response_mask",
    "loss_mask",
    "input_ids",
    "attention_mask",
    "position_ids",
    "rollout_log_probs",
    "rollout_topk_ids",
    "rollout_topk_log_probs",
    "rollout_support_complete",
    "routed_experts",
    "rm_scores",
    "teacher_logprobs",
    "teacher_ids",
}
_SEQ_FIRST_MULTI_DIM_FIELDS = {
    "routed_experts",
    "rollout_topk_ids",
    "rollout_topk_log_probs",
    "teacher_logprobs",
    "teacher_ids",
}
_PASSTHROUGH_SAMPLE_KEYS = (
    "uid",
    "raw_prompt",
    "data_source",
    "reward_model",
    "extra_info",
    "tools_kwargs",
    "agent_name",
)


class TQEncoder:
    """Encode session trajectories into a TransferQueue batch with aligned ragged tensors."""

    def __init__(self, processor=None):
        self.processor = processor

    def encode(self, source, trajectories: list[Trajectory]) -> dict[str, Any]:
        fields, tags = [], []
        for trajectory in trajectories:
            field, tag = self._record(trajectory, source)
            fields.append(field)
            tags.append(tag)
        return {
            "keys": [f"{source.uid}_{source.session_index}_{i}" for i in range(len(fields))],
            "fields": self._to_tensordict(fields),
            "tags": tags,
            "partition_id": source.partition_id,
        }

    def _record(self, trajectory: Trajectory, source) -> tuple[dict[str, Any], dict[str, Any]]:
        prompts = torch.tensor(trajectory.prompt_ids, dtype=torch.long)
        responses = torch.tensor(trajectory.response_ids, dtype=torch.long)
        response_mask = torch.tensor(trajectory.response_mask, dtype=torch.long)
        input_ids = torch.cat([prompts, responses], dim=0)
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)
        prompt_len, response_len = prompts.size(0), responses.size(0)

        mm_inputs = self._multimodal_inputs(
            input_ids, trajectory.multi_modal_data, trajectory.extra_fields.get("mm_processor_kwargs")
        )
        position_ids = self._position_ids(input_ids.unsqueeze(0), attention_mask.unsqueeze(0), mm_inputs).squeeze(0)

        rm_scores = torch.zeros_like(responses, dtype=torch.float32)
        if trajectory.reward_score is not None and response_len > 0:
            rm_scores[-1] = float(trajectory.reward_score)

        field: dict[str, Any] = {
            "prompts": prompts,
            "responses": responses,
            "response_mask": response_mask,
            "loss_mask": response_mask,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "multi_modal_inputs": mm_inputs,
            "rm_scores": rm_scores,
            "extra_fields": {**trajectory.extra_fields, "reward_extra_info": dict(trajectory.reward_metrics)},
            "session_id": source.session_index,
            "global_steps": source.global_steps,
            "num_turns": torch.tensor(int(trajectory.num_turns), dtype=torch.long),
        }
        if trajectory.response_logprobs is not None:
            field["rollout_log_probs"] = torch.tensor(trajectory.response_logprobs, dtype=torch.float32)
        if trajectory.response_topk_ids is not None and trajectory.response_topk_log_probs is not None:
            from verl.trainer.ppo.score_centering import pad_rollout_topk

            field["rollout_topk_ids"], field["rollout_topk_log_probs"] = pad_rollout_topk(
                trajectory.response_topk_ids, trajectory.response_topk_log_probs, prompt_length=prompt_len
            )
            if trajectory.response_support_complete is not None:
                complete = torch.ones(input_ids.size(0), dtype=torch.bool)
                complete[prompt_len - 1 : prompt_len - 1 + response_len] = torch.as_tensor(
                    trajectory.response_support_complete, dtype=torch.bool, device="cpu"
                )
                field["rollout_support_complete"] = complete
        if trajectory.routed_experts is not None:
            experts = torch.as_tensor(trajectory.routed_experts, device="cpu")
            if experts.dim() == 3:
                aligned = torch.zeros((input_ids.size(0), experts.shape[1], experts.shape[2]), dtype=experts.dtype)
                covered = min(experts.shape[0], input_ids.size(0))
                aligned[:covered] = experts[:covered]
                field["routed_experts"] = aligned

        for key in _PASSTHROUGH_SAMPLE_KEYS:
            if key in source.sample_fields:
                field[key] = source.sample_fields[key]

        min_steps = trajectory.extra_fields.get("min_global_steps")
        max_steps = trajectory.extra_fields.get("max_global_steps")
        tag: dict[str, Any] = {
            "global_steps": source.global_steps,
            "min_global_steps": source.global_steps if min_steps is None else min_steps,
            "max_global_steps": source.global_steps if max_steps is None else max_steps,
            "status": "success",
            "prompt_len": prompt_len,
            "response_len": response_len,
            "seq_len": prompt_len + response_len,
            "uid": source.uid,
        }
        if (reason := trajectory.extra_fields.get("materialization_reason")) is not None:
            tag["materialization_reason"] = reason
        return field, tag

    def _multimodal_inputs(
        self,
        input_ids: torch.Tensor,
        multi_modal_data: dict[str, Any] | None,
        mm_processor_kwargs: dict[str, Any] | None,
    ) -> dict[str, torch.Tensor]:
        if self.processor is None or not multi_modal_data:
            return {}
        images = multi_modal_data.get("images")
        videos = multi_modal_data.get("videos")
        audios = multi_modal_data.get("audios")
        qwen3_video = bool(videos) and any(cls.__name__ == "Qwen3VLProcessor" for cls in type(self.processor).__mro__)
        if qwen3_video:
            current_text = self.processor.image_token * len(images or []) + self.processor.video_token * len(videos)
            sequence_input: dict[str, Any] = {"text": [current_text]}
        else:
            sequence_input = {
                "input_ids": collapse_vision_tokens(input_ids.reshape(-1).tolist(), self.processor),
                "tokenizer": getattr(self.processor, "tokenizer", None),
            }
        out = build_multimodal_processor_inputs(
            self.processor,
            **sequence_input,
            images=images,
            videos=videos,
            audio=audios,
            mm_processor_kwargs={"do_sample_frames": False, **(mm_processor_kwargs or {})},
        )
        if qwen3_video and "mm_token_type_ids" in out:
            out["mm_token_type_ids"] = self.processor.create_mm_token_type_ids(input_ids.reshape(1, -1).tolist())
        out.pop("input_ids", None)
        out.pop("attention_mask", None)
        mm_inputs = dict(out.convert_to_tensors("pt")) if hasattr(out, "convert_to_tensors") else dict(out)
        if (grid := mm_inputs.get("image_grid_thw")) is not None:
            mm_inputs["images_seqlens"] = torch.repeat_interleave(grid[:, 1] * grid[:, 2], grid[:, 0])
        return mm_inputs

    def _position_ids(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        mm_inputs: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        if self.processor is None or not hasattr(self.processor, "get_rope_index"):
            return compute_position_id_with_mask(attention_mask)
        kwargs: dict[str, Any] = {
            "image_grid_thw": mm_inputs.get("image_grid_thw"),
            "video_grid_thw": mm_inputs.get("video_grid_thw"),
        }
        if mm_inputs.get("mm_token_type_ids") is not None:
            token_types = torch.zeros_like(input_ids)
            image_token_id = get_processor_token_id(self.processor, "image")
            video_token_id = get_processor_token_id(self.processor, "video")
            if image_token_id is not None:
                token_types[0][input_ids[0] == image_token_id] = 1
            if video_token_id is not None:
                token_types[0][input_ids[0] == video_token_id] = 2
            kwargs["mm_token_type_ids"] = token_types
        elif not mm_inputs and "mm_token_type_ids" in inspect.signature(self.processor.get_rope_index).parameters:
            kwargs["mm_token_type_ids"] = torch.zeros_like(input_ids)

        vision_pos, _ = self.processor.get_rope_index(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        valid = attention_mask[0].bool()
        text_pos = torch.ones((1, input_ids.shape[1]), dtype=torch.long, device=input_ids.device)
        text_pos[0, valid] = torch.arange(valid.sum().item(), device=input_ids.device)
        return torch.cat((text_pos.unsqueeze(0), vision_pos.transpose(0, 1)), dim=1)

    @staticmethod
    def _to_tensordict(fields: list[dict[str, Any]]) -> TensorDict:
        if fields:
            shared = set(fields[0]).intersection(*(f.keys() for f in fields[1:]))
            for f in fields:
                for key in list(f):
                    if key not in shared:
                        f.pop(key, None)
        td = tu.list_of_dict_to_tensordict(fields)
        for key in _NESTED_SEQUENCE_FIELDS:
            if key not in fields[0]:
                continue
            values = [f[key] for f in fields]
            if not all(isinstance(v, torch.Tensor) for v in values):
                continue
            if key in _SEQ_FIRST_MULTI_DIM_FIELDS:
                ragged_idx = 1
            elif key == "position_ids" and values[0].dim() == 2:
                ragged_idx = 2
            else:
                ragged_idx = None
            td[key] = tu.nested_tensor_from_tensor_list(values, ragged_idx=ragged_idx)
        return td
