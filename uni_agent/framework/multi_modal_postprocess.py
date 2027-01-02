from __future__ import annotations

import inspect
from typing import Any

import torch

from verl.utils.tensor.model import compute_position_id_with_mask
from verl.utils.tokenizer import (
    build_multimodal_processor_inputs,
    collapse_vision_tokens,
    get_processor_token_id,
)

# Behavior mirrors `_compute_multi_modal_inputs` / `_compute_position_ids`
# in `verl/experimental/agent_loop/agent_loop.py`.


def _to_plain_tensor_dict(processor_output) -> dict[str, torch.Tensor]:
    if hasattr(processor_output, "convert_to_tensors"):
        processor_output = processor_output.convert_to_tensors("pt")
    return dict(processor_output)


def compute_multi_modal_inputs(
    processor,
    input_ids: torch.Tensor,
    multi_modal_data: dict[str, Any] | None,
    mm_processor_kwargs: dict[str, Any] | None = None,
) -> dict[str, torch.Tensor]:
    """Return processor-produced multimodal tensors for a single sample."""
    if processor is None or not multi_modal_data:
        return {}

    images = multi_modal_data.get("images")
    videos = multi_modal_data.get("videos")
    audios = multi_modal_data.get("audios")
    qwen3_video = bool(videos) and any(cls.__name__ == "Qwen3VLProcessor" for cls in type(processor).__mro__)
    if qwen3_video:
        # Qwen3-VL expands each video into timestamped temporal blocks, which
        # cannot be fed back as separate videos. Only rebuild media features:
        # use one placeholder per media item and keep the trajectory IDs.
        current_text = processor.image_token * len(images or []) + processor.video_token * len(videos)
        sequence_input: dict[str, Any] = {"text": [current_text]}
    else:
        sequence_input = {
            "input_ids": collapse_vision_tokens(input_ids.reshape(-1).tolist(), processor),
            "tokenizer": getattr(processor, "tokenizer", None),
        }

    processor_kwargs = dict(mm_processor_kwargs or {})
    processor_kwargs.setdefault("do_sample_frames", False)
    multi_modal_inputs = build_multimodal_processor_inputs(
        processor,
        **sequence_input,
        images=images,
        videos=videos,
        audio=audios,
        mm_processor_kwargs=processor_kwargs,
    )
    if qwen3_video and "mm_token_type_ids" in multi_modal_inputs:
        # The processor-only prompt differs from the training trajectory.
        multi_modal_inputs["mm_token_type_ids"] = processor.create_mm_token_type_ids(input_ids.reshape(1, -1).tolist())
    multi_modal_inputs.pop("input_ids", None)
    multi_modal_inputs.pop("attention_mask", None)
    multi_modal_inputs = _to_plain_tensor_dict(multi_modal_inputs)

    image_grid_thw = multi_modal_inputs.get("image_grid_thw")
    if image_grid_thw is not None:
        images_seqlens = torch.repeat_interleave(image_grid_thw[:, 1] * image_grid_thw[:, 2], image_grid_thw[:, 0])
        multi_modal_inputs["images_seqlens"] = images_seqlens
    return multi_modal_inputs


def compute_position_ids(
    processor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    multi_modal_inputs: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Return position ids using the model's layout, including text-only samples."""
    # M-RoPE models need the same position layout for every trajectory in a
    # batch. An empty media payload does not make the model text-only: let its
    # RoPE implementation supply the text positions as well. Other processors
    # (including multimodal models without M-RoPE) use ordinary 1D positions.
    if processor is None or not hasattr(processor, "get_rope_index"):
        return compute_position_id_with_mask(attention_mask)

    multi_modal_kwargs = {
        "image_grid_thw": multi_modal_inputs.get("image_grid_thw"),
        "video_grid_thw": multi_modal_inputs.get("video_grid_thw"),
    }
    if multi_modal_inputs.get("mm_token_type_ids") is not None:
        mm_token_type_ids = torch.zeros_like(input_ids)
        image_token_id = get_processor_token_id(processor, "image")
        video_token_id = get_processor_token_id(processor, "video")
        if image_token_id is not None:
            mm_token_type_ids[0][input_ids[0] == image_token_id] = 1
        if video_token_id is not None:
            mm_token_type_ids[0][input_ids[0] == video_token_id] = 2
        multi_modal_kwargs["mm_token_type_ids"] = mm_token_type_ids
    elif not multi_modal_inputs and "mm_token_type_ids" in inspect.signature(processor.get_rope_index).parameters:
        # Newer model implementations require modality IDs even for text-only
        # samples, whose processor payload is empty. Keep older signatures valid.
        multi_modal_kwargs["mm_token_type_ids"] = torch.zeros_like(input_ids)

    vision_position_ids, _ = processor.get_rope_index(
        input_ids=input_ids,
        attention_mask=attention_mask,
        **multi_modal_kwargs,
    )
    vision_position_ids = vision_position_ids.transpose(0, 1)

    valid_mask = attention_mask[0].bool()
    text_position_ids = torch.ones((1, input_ids.shape[1]), dtype=torch.long, device=input_ids.device)
    text_position_ids[0, valid_mask] = torch.arange(valid_mask.sum().item(), device=input_ids.device)
    text_position_ids = text_position_ids.unsqueeze(0)
    return torch.cat((text_position_ids, vision_position_ids), dim=1)
