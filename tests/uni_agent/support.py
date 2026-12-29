import asyncio
import json
import logging
import os
import signal

import torch

from uni_agent.tasks import TaskResult
from verl.workers.rollout.replica import TokenOutput


async def logging_runner(**kwargs):
    logging.getLogger("test.runner").info("runner task log")
    return None


async def typed_result_runner(**kwargs):
    return TaskResult(reward=0.75, accuracy=1.0, finished=False)


async def worker_killing_runner(*, attempts_path: str, **kwargs):
    """Kill the Ray worker running this runner on its first attempt; succeed on any later attempt."""
    with open(attempts_path, "a") as attempts:
        attempts.write("attempt\n")
    with open(attempts_path) as attempts:
        first_attempt = len(attempts.readlines()) == 1
    if first_attempt:
        os.kill(os.getpid(), signal.SIGKILL)
    return TaskResult(reward=1.0, accuracy=1.0, finished=True)


class FakeTokenizer:
    # The fake template terminates each message with a newline and has no
    # additional turn separator after that close token.
    eos_token_id = ord("\n")

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, tools=None, **kwargs):
        parts = []
        for message in messages:
            parts.append(f"{message['role']}:{self._normalize_content(message.get('content', ''))}\n")
        if add_generation_prompt:
            parts.append("assistant:")
        text = "".join(parts)
        if tokenize:
            return [ord(char) for char in text]
        return text

    def decode(self, token_ids, skip_special_tokens=True):
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        normalized = []
        for token_id in token_ids:
            if hasattr(token_id, "item"):
                token_id = token_id.item()
            normalized.append(int(token_id))
        return "".join(chr(token_id) for token_id in normalized)

    def encode(self, text, add_special_tokens=False):
        return [ord(char) for char in text]

    def _normalize_content(self, content):
        if isinstance(content, list):
            return "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
        if content is None:
            return ""
        return str(content)


class QwenVLTokenizer(FakeTokenizer):
    """FakeTokenizer variant with the Qwen ChatML end-of-turn token."""

    _SPECIAL_IDS = {
        "<|im_end|>": 151645,
    }

    def convert_tokens_to_ids(self, token):
        return self._SPECIAL_IDS.get(token)


class FakeProcessor:
    class _ImageProcessor:
        patch_size = 16

    image_token_id = 32001
    video_token_id = 32002

    def __init__(self):
        self.image_processor = self._ImageProcessor()
        self.tokenizer = FakeTokenizer()
        self.last_processor_call = None
        self.last_get_rope_index_call = None

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, tools=None, **kwargs):
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
            tools=tools,
            **kwargs,
        )

    def __call__(
        self,
        *,
        text,
        images=None,
        videos=None,
        video_metadata=None,
        return_tensors=None,
        do_sample_frames=False,
        **kwargs,
    ):
        assert len(text) == 1
        self.last_processor_call = {
            "text": list(text),
            "images": None if images is None else list(images),
            "videos": None if videos is None else list(videos),
            "video_metadata": None if video_metadata is None else list(video_metadata),
            "return_tensors": return_tensors,
            "do_sample_frames": do_sample_frames,
            "extra_kwargs": dict(kwargs),
        }

        prompt_ids = self.tokenizer.encode(text[0], add_special_tokens=False)
        media_token_ids = []
        if images:
            media_token_ids.extend([self.image_token_id] * len(images))
        if videos:
            media_token_ids.extend([self.video_token_id] * len(videos))
        # Real VL processors expand media placeholders inside the rendered
        # message, before a trailing assistant scaffold. Preserve that prefix
        # stability so Continuous Token can suffix-diff renders with and without
        # ``add_generation_prompt``.
        generation_prompt_ids = self.tokenizer.encode("assistant:", add_special_tokens=False)
        if media_token_ids and prompt_ids[-len(generation_prompt_ids) :] == generation_prompt_ids:
            prompt_ids[-len(generation_prompt_ids) :] = media_token_ids + generation_prompt_ids
        else:
            prompt_ids.extend(media_token_ids)

        input_ids = torch.tensor([prompt_ids], dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        output = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

        if images:
            image_count = len(images)
            output["pixel_values"] = torch.arange(image_count * 12, dtype=torch.float32).reshape(image_count, 3, 2, 2)
            output["image_grid_thw"] = torch.tensor([[1, 2, 3]] * image_count, dtype=torch.long)
            output["mm_token_type_ids"] = torch.ones_like(input_ids)

        if videos:
            video_count = len(videos)
            output["pixel_values_videos"] = torch.arange(video_count * 24, dtype=torch.float32).reshape(
                video_count, 3, 2, 4
            )
            output["video_grid_thw"] = torch.tensor([[1, 3, 4]] * video_count, dtype=torch.long)
            output["mm_token_type_ids"] = torch.ones_like(input_ids)

        return output

    def get_rope_index(
        self,
        *,
        input_ids,
        attention_mask,
        image_grid_thw=None,
        video_grid_thw=None,
        mm_token_type_ids=None,
        **kwargs,
    ):
        self.last_get_rope_index_call = {
            "input_ids": input_ids.clone(),
            "attention_mask": attention_mask.clone(),
            "image_grid_thw": None if image_grid_thw is None else image_grid_thw.clone(),
            "video_grid_thw": None if video_grid_thw is None else video_grid_thw.clone(),
            "mm_token_type_ids": None if mm_token_type_ids is None else mm_token_type_ids.clone(),
        }
        seq_len = input_ids.shape[1]
        base = torch.arange(seq_len, dtype=torch.long, device=input_ids.device)
        vision_position_ids = torch.stack(
            [
                base + 100,
                base + 200,
                base + 300,
            ],
            dim=0,
        ).unsqueeze(1)
        return vision_position_ids, None


async def fake_vision_info_extractor(messages, image_patch_size, config=None):
    assert image_patch_size == 16
    images = []
    videos = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "image_url":
                image_url = part.get("image_url", {})
                if isinstance(image_url, dict) and image_url.get("url"):
                    images.append(image_url["url"])
            elif part.get("type") == "video_url":
                video_url = part.get("video_url", {})
                if isinstance(video_url, dict) and video_url.get("url"):
                    videos.append(video_url["url"])
    return images or None, videos or None


class SingleUseVisionInfoExtractor:
    def __init__(self):
        self.calls = 0

    async def __call__(self, messages, image_patch_size, config=None):
        self.calls += 1
        if self.calls > 1:
            raise AssertionError("vision_info_extractor should not be called again on continuation")
        return await fake_vision_info_extractor(messages, image_patch_size=image_patch_size, config=config)


class InspectingBackend:
    def __init__(self):
        self.calls = []
        self.next_error = None

    async def generate(
        self,
        request_id,
        *,
        prompt_ids,
        sampling_params,
        image_data=None,
        video_data=None,
        mm_processor_kwargs=None,
    ):
        if self.next_error is not None:
            error = self.next_error
            self.next_error = None
            raise error
        self.calls.append(
            {
                "request_id": request_id,
                "prompt_ids": list(prompt_ids),
                "sampling_params": dict(sampling_params),
                "image_data": image_data,
                "video_data": video_data,
            }
        )
        payload = json.dumps(
            {
                "request_id": request_id,
                "prompt_ids": list(prompt_ids),
                "sampling_params": dict(sampling_params),
                "image_data": image_data,
                "video_data": video_data,
            },
            sort_keys=True,
        )
        token_ids = [ord(char) for char in payload]
        return TokenOutput(
            token_ids=token_ids,
            log_probs=[-0.1] * len(token_ids),
            stop_reason="completed",
        )


class InspectingSequencedBackend:
    def __init__(self, steps):
        self.steps = list(steps)

    async def generate(
        self,
        request_id,
        *,
        prompt_ids,
        sampling_params,
        image_data=None,
        video_data=None,
        mm_processor_kwargs=None,
    ):
        step = self.steps.pop(0)
        if step == "__inspect__":
            text = json.dumps(
                {
                    "request_id": request_id,
                    "prompt_ids": list(prompt_ids),
                    "sampling_params": dict(sampling_params),
                    "image_data": image_data,
                    "video_data": video_data,
                },
                sort_keys=True,
            )
        elif isinstance(step, Exception):
            raise step
        else:
            text = step

        token_ids = [ord(char) for char in text]
        return TokenOutput(
            token_ids=token_ids,
            log_probs=[-0.1] * len(token_ids),
            stop_reason="completed",
        )


class QueuedBackend:
    def __init__(self, responses):
        self._responses = list(responses)

    async def generate(
        self,
        request_id,
        *,
        prompt_ids,
        sampling_params,
        image_data=None,
        video_data=None,
        mm_processor_kwargs=None,
    ):
        text = self._responses.pop(0)
        token_ids = [ord(char) for char in text]
        return TokenOutput(
            token_ids=token_ids,
            log_probs=[-0.1] * len(token_ids),
            stop_reason="completed",
        )


class FileGenerationTrace:
    """Appends generation-tracer events to the file named in the trace carrier."""

    def __init__(self, path, request):
        self._path = path
        self._write("start", {"messages": request["messages"]})

    def _write(self, name, payload=None):
        with open(self._path, "a") as file:
            file.write(json.dumps([name, payload]) + "\n")

    def capacity_exhausted(self, **kwargs):
        self._write("capacity_exhausted")

    def success(self, **kwargs):
        self._write("success", {"chain_id": kwargs["chain_id"], "content": kwargs["assistant_msg"]["content"]})

    def failure(self, exc):
        self._write("failure", str(exc))

    def report(self):
        self._write("report")


def file_generation_tracer(identity, request):
    # Defined in an importable module so Ray can ship it to Gateway actors by reference.
    return FileGenerationTrace(identity["trace_file"], request)


class RecordingLLMClient:
    def __init__(self, response_text="OK"):
        self.response_text = response_text
        self.calls = []

    async def generate(self, request_id, *, prompt_ids, sampling_params, image_data=None, video_data=None, **kwargs):
        self.calls.append(
            {
                "request_id": request_id,
                "prompt_ids": list(prompt_ids),
                "sampling_params": dict(sampling_params),
                "image_data": image_data,
                "video_data": video_data,
                "kwargs": dict(kwargs),
            }
        )
        token_ids = [ord(char) for char in self.response_text]
        return TokenOutput(
            token_ids=token_ids,
            log_probs=[-0.1] * len(token_ids),
            stop_reason="completed",
        )


class RejectRequestEnvelopeBackend:
    def __init__(self, response_text: str = "OK", expected_sampling_params: dict | None = None):
        self.response_text = response_text
        self.expected_sampling_params = expected_sampling_params

    async def generate(
        self,
        request_id,
        *,
        prompt_ids,
        sampling_params,
        image_data=None,
        video_data=None,
        mm_processor_kwargs=None,
    ):
        assert "messages" not in sampling_params
        assert "model" not in sampling_params
        assert "tools" not in sampling_params
        if self.expected_sampling_params is None:
            assert sampling_params["temperature"] == 0.25
        else:
            assert sampling_params == self.expected_sampling_params
        token_ids = [ord(char) for char in self.response_text]
        return TokenOutput(
            token_ids=token_ids,
            log_probs=[-0.1] * len(token_ids),
            stop_reason="completed",
        )


class FailingBackend:
    def __init__(self, error_message: str = "backend failure"):
        self.error_message = error_message
        self.calls = []

    async def generate(
        self,
        request_id,
        *,
        prompt_ids,
        sampling_params,
        image_data=None,
        video_data=None,
        mm_processor_kwargs=None,
    ):
        self.calls.append(
            {
                "request_id": request_id,
                "prompt_ids": list(prompt_ids),
                "sampling_params": dict(sampling_params),
                "image_data": image_data,
                "video_data": video_data,
            }
        )
        raise RuntimeError(self.error_message)


class SequencedBackend:
    def __init__(self, steps):
        self.steps = list(steps)
        self.calls = []

    async def generate(
        self,
        request_id,
        *,
        prompt_ids,
        sampling_params,
        image_data=None,
        video_data=None,
        mm_processor_kwargs=None,
    ):
        self.calls.append(
            {
                "request_id": request_id,
                "prompt_ids": list(prompt_ids),
                "sampling_params": dict(sampling_params),
                "image_data": image_data,
                "video_data": video_data,
                "mm_processor_kwargs": mm_processor_kwargs,
            }
        )
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        token_ids = [ord(char) for char in step]
        return TokenOutput(
            token_ids=token_ids,
            log_probs=[-0.1] * len(token_ids),
            stop_reason="completed",
        )


class RecordingConcurrentBackend:
    def __init__(self, responses, delay: float = 0.05):
        self._responses = list(responses)
        self._delay = delay
        self.call_windows = []

    async def generate(
        self,
        request_id,
        *,
        prompt_ids,
        sampling_params,
        image_data=None,
        video_data=None,
        mm_processor_kwargs=None,
    ):
        started_at = asyncio.get_running_loop().time()
        try:
            await asyncio.sleep(self._delay)
            text = self._responses.pop(0)
            token_ids = [ord(char) for char in text]
            return TokenOutput(
                token_ids=token_ids,
                log_probs=[-0.1] * len(token_ids),
                stop_reason="completed",
            )
        finally:
            finished_at = asyncio.get_running_loop().time()
            self.call_windows.append((request_id, started_at, finished_at))
