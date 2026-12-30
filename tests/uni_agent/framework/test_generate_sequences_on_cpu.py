from __future__ import annotations

import asyncio
import json
import logging
import types
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
import torch

from tests.uni_agent.framework.support import (
    _async_noop_runner,
    _build_framework_with_agent_runners,
    _build_prompts,
    _FakeGatewayManager,
    _inline_runner_config,
    _trajectory,
)
from tests.uni_agent.support import logging_runner
from uni_agent.framework.framework import GatewayAgentFramework, _align_routed_experts
from uni_agent.gateway.session import Trajectory
from uni_agent.tasks import TaskResult
from verl.utils import tensordict_utils as tu

_RUNNER_CALLS = []
_POSTPROCESSOR_CALLS = []
_NOT_CALLABLE_POSTPROCESSOR = 42


def _recording_trajectory_postprocessor(trajectories, *, task_result, policy=None):
    _POSTPROCESSOR_CALLS.append((trajectories, policy))
    return list(reversed(trajectories))


async def _async_trajectory_postprocessor(trajectories, *, task_result):
    assert task_result == TaskResult()
    await asyncio.sleep(0)
    return list(trajectories[-1:])


def _mutating_task_result_postprocessor(trajectories, *, task_result):
    _POSTPROCESSOR_CALLS.append((trajectories, task_result))
    task_result.reward = -1.0
    task_result.accuracy = -1.0
    task_result.finished = not task_result.finished
    task_result.extra_info["nested"]["values"].append(-1)
    return list(trajectories)


def _empty_trajectory_postprocessor(_trajectories, *, task_result):
    return []


def _tuple_trajectory_postprocessor(trajectories, *, task_result):
    return tuple(trajectories)


def _invalid_item_trajectory_postprocessor(trajectories, *, task_result):
    return ["not-a-trajectory"]


def _dropping_finalized_field_postprocessor(trajectories, *, task_result, field):
    replacement = {} if field == "reward_metrics" else None
    return [replace(trajectories[-1], **{field: replacement})]


async def _config_recording_runner(*, raw_prompt, session, sample_index, marker=None, **kwargs):
    _RUNNER_CALLS.append(
        {
            "runner": marker,
            "raw_prompt": raw_prompt,
            "session_id": session.session_id,
            "base_url": session.base_url,
            "sample_index": sample_index,
            "kwargs": dict(kwargs),
        }
    )
    return TaskResult()


class _ConfigRecordingClassRunner:
    def __init__(self, marker=None):
        self.marker = marker

    async def __call__(self, *, raw_prompt, session, sample_index, tools_kwargs, **kwargs):
        _RUNNER_CALLS.append(
            {
                "runner": self.marker,
                "raw_prompt": raw_prompt,
                "session_id": session.session_id,
                "base_url": session.base_url,
                "sample_index": sample_index,
                "kwargs": {**dict(kwargs), "tools_kwargs": tools_kwargs},
            }
        )
        return TaskResult()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reward_model_enabled", "enable_resource_pool", "custom_reward_path", "expected_warnings"),
    [
        (True, False, "pkg://custom_reward.py", 1),
        (False, False, "pkg://custom_reward.py", 0),
        (True, True, "pkg://custom_reward.py", 0),
        (True, False, None, 0),
    ],
)
async def test_from_config_warns_for_unsupported_colocated_hybrid_reward(
    caplog,
    reward_model_enabled,
    enable_resource_pool,
    custom_reward_path,
    expected_warnings,
):
    reward_config = {
        "reward_model": {
            "enable": reward_model_enabled,
            "enable_resource_pool": enable_resource_pool,
        },
        "custom_reward_function": {"path": custom_reward_path},
    }

    with caplog.at_level(logging.WARNING, logger="uni_agent.framework.framework"):
        await _build_framework_with_agent_runners(
            agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
            gateway_manager=_FakeGatewayManager({}),
            reward_config=reward_config,
        )

    warnings = [record for record in caplog.records if "colocated reward model" in record.getMessage()]
    assert len(warnings) == expected_warnings


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize(
    (
        "data_config",
        "agent_framework_config",
        "expected_rollback",
        "expected_cache",
        "expected_chat_template_kwargs",
        "expected_mm_processor_kwargs",
    ),
    [
        ({}, {}, True, True, {}, {}),
        (
            {
                "apply_chat_template_kwargs": {"thinking": True},
                "mm_processor_kwargs": {"max_pixels": 1024},
            },
            {"enable_last_assistant_rollback": False},
            False,
            True,
            {"thinking": True},
            {"max_pixels": 1024},
        ),
        ({}, {"enable_tool_parser_cache": False}, True, False, {}, {}),
        ({}, {"coalesce_reserved_exact_requests": False}, True, True, {}, {}),
    ],
)
def test_build_gateway_manager_wires_gateway_config_defaults(
    monkeypatch,
    data_config,
    agent_framework_config,
    expected_rollback,
    expected_cache,
    expected_chat_template_kwargs,
    expected_mm_processor_kwargs,
):
    from omegaconf import OmegaConf

    from uni_agent.framework import entry as entry_module

    class _ModelConfig:
        tokenizer = object()
        processor = None
        hf_config = types.SimpleNamespace(model_type="deepseek_v4")

    class _RolloutConfig:
        name = "vllm"
        prompt_length = 128
        response_length = 64
        multi_turn = types.SimpleNamespace(format="hermes")

    captured = {}

    class _FakeGatewayManager:
        def __init__(self, *, llm_client, gateway_count, gateway_actor_config):
            captured["llm_client"] = llm_client
            captured["gateway_count"] = gateway_count
            captured["gateway_actor_config"] = gateway_actor_config

    monkeypatch.setattr(
        entry_module,
        "omega_conf_to_dataclass",
        lambda cfg: _RolloutConfig() if "multi_turn" in cfg else _ModelConfig(),
    )
    monkeypatch.setattr(entry_module, "GatewayManager", _FakeGatewayManager)

    llm_client = object()
    config = OmegaConf.create(
        {
            "data": data_config,
            "actor_rollout_ref": {
                "model": {},
                "rollout": {
                    "name": "vllm",
                    "prompt_length": 128,
                    "response_length": 64,
                    "multi_turn": {"format": "hermes"},
                    "custom": {
                        "agent_framework": {
                            "gateway_count": 2,
                            **agent_framework_config,
                        }
                    },
                },
            },
        }
    )

    manager = entry_module.build_gateway_manager(config=config, llm_client=llm_client)

    assert isinstance(manager, _FakeGatewayManager)
    assert captured["llm_client"] is llm_client
    assert captured["gateway_count"] == 2
    assert captured["gateway_actor_config"].prompt_length == 128
    assert captured["gateway_actor_config"].response_length == 64
    assert captured["gateway_actor_config"].tool_parser_name == "hermes"
    assert captured["gateway_actor_config"].rollout_backend == "vllm"
    assert captured["gateway_actor_config"].enable_last_assistant_rollback is expected_rollback
    assert captured["gateway_actor_config"].enable_tool_parser_cache is expected_cache
    assert captured["gateway_actor_config"].coalesce_reserved_exact_requests is agent_framework_config.get(
        "coalesce_reserved_exact_requests", True
    )
    assert captured["gateway_actor_config"].hf_model_type == "deepseek_v4"
    assert isinstance(captured["gateway_actor_config"].apply_chat_template_kwargs, dict)
    assert captured["gateway_actor_config"].apply_chat_template_kwargs == expected_chat_template_kwargs
    assert captured["gateway_actor_config"].mm_processor_kwargs == expected_mm_processor_kwargs


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize(
    ("configured", "expected"),
    [(None, None), ([], set()), (["temperature", "max_tokens"], {"temperature", "max_tokens"})],
)
def test_build_gateway_manager_wires_allowed_request_sampling_keys(monkeypatch, configured, expected):
    from omegaconf import OmegaConf

    from uni_agent.framework import entry as entry_module

    class ModelConfig:
        tokenizer = object()
        processor = None
        hf_config = types.SimpleNamespace(model_type="test")

    class RolloutConfig:
        name = "vllm"
        prompt_length = 128
        response_length = 64
        multi_turn = types.SimpleNamespace(format="hermes")

    captured = {}

    class Manager:
        def __init__(self, *, gateway_actor_config, **kwargs):
            captured["config"] = gateway_actor_config

    monkeypatch.setattr(
        entry_module,
        "omega_conf_to_dataclass",
        lambda cfg: RolloutConfig() if "multi_turn" in cfg else ModelConfig(),
    )
    monkeypatch.setattr(entry_module, "GatewayManager", Manager)
    af = {"gateway_count": 1}
    if configured is not None:
        af["allowed_request_sampling_param_keys"] = configured
    config = OmegaConf.create(
        {
            "data": {},
            "actor_rollout_ref": {
                "model": {},
                "rollout": {
                    "name": "vllm",
                    "prompt_length": 128,
                    "response_length": 64,
                    "multi_turn": {"format": "hermes"},
                    "custom": {"agent_framework": af},
                },
            },
        }
    )
    entry_module.build_gateway_manager(config=config, llm_client=object())
    assert captured["config"].allowed_request_sampling_param_keys == expected


@pytest.mark.cpu
@pytest.mark.level0
def test_build_gateway_manager_rejects_invalid_allowed_request_sampling_keys(monkeypatch):
    from omegaconf import OmegaConf

    from uni_agent.framework import entry as entry_module

    config = OmegaConf.create(
        {
            "data": {},
            "actor_rollout_ref": {
                "model": {},
                "rollout": {
                    "name": "vllm",
                    "prompt_length": 128,
                    "response_length": 64,
                    "multi_turn": {"format": "hermes"},
                    "custom": {
                        "agent_framework": {"gateway_count": 1, "allowed_request_sampling_param_keys": "temperature"}
                    },
                },
            },
        }
    )
    with pytest.raises(ValueError, match="allowed_request_sampling_param_keys"):
        entry_module.build_gateway_manager(config=config, llm_client=object())


# Mirrors the session half of verl.trainer.ppo.v1.tq_schema, which the pinned VERL may not ship.
_FAKE_SESSION_TQ_SCHEMA = types.SimpleNamespace(
    SESSION_RUNNING="running",
    SESSION_FINISHED="finished",
    SESSION_FAILURE="failure",
    session_key=lambda uid, session_id: f"{uid}_{session_id}",
    session_tag=lambda status, session_id: {"is_session": True, "status": status, "session_id": session_id},
)


@pytest.fixture
def session_tq_schema(fake_tq, monkeypatch):
    from uni_agent.framework import framework as framework_module

    monkeypatch.setattr(framework_module, "_session_tq_schema", lambda: _FAKE_SESSION_TQ_SCHEMA)
    return _FAKE_SESSION_TQ_SCHEMA


def _session_puts(fake_tq):
    return [put for put in fake_tq.puts if put["tag"].get("is_session")]


def _install_fake_score(monkeypatch, *, score_from_sample_fields=None, default_score=1.0):
    """Replace GatewayAgentFramework._score_trajectories with a fake.

    Keeps ``generate_sequences`` tests focused on TQ output by returning the
    same deterministic score for every trajectory in the session.
    """
    from uni_agent.framework.framework import GatewayAgentFramework

    async def fake_score(self, trajectories, sample_fields, task_result):
        if score_from_sample_fields is not None:
            score = float(score_from_sample_fields(sample_fields))
        else:
            score = float(default_score)
        return [(score, {})] * len(trajectories)

    monkeypatch.setattr(GatewayAgentFramework, "_score_trajectories", fake_score)


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_agent_runners_registry_materializes_runners_and_selects_by_agent_name(fake_tq):
    """Function and class runners keep per-runner kwargs, and each prompt's
    ``agent_name`` selects the matching runner without leaking internals."""
    runtime = _FakeGatewayManager(
        {
            "session-sample-0-rollout-0": [_trajectory()],
            "session-sample-1-rollout-0": [_trajectory()],
        }
    )
    _RUNNER_CALLS.clear()
    runner_fqn = f"{__name__}._config_recording_runner"
    prompts = _build_prompts(count=2, global_steps=6)
    prompts["agent_name"] = tu.get_tensordict(
        tensor_dict={"agent_name": ["deepeyes", "swe"]},
        non_tensor_dict={},
    )["agent_name"]

    framework = await _build_framework_with_agent_runners(
        agent_runners={
            "deepeyes": {
                "runner_fqn": runner_fqn,
                "runner_kwargs": {"marker": "deepeyes"},
                "dispatch_mode": "inline_async",
            },
            "swe": {
                "runner_fqn": f"{__name__}._ConfigRecordingClassRunner",
                "runner_kwargs": {"marker": "swe"},
                "dispatch_mode": "inline_async",
            },
        },
        gateway_manager=runtime,
    )

    await framework.generate_sequences(prompts)

    calls = sorted(_RUNNER_CALLS, key=lambda call: call["sample_index"])
    assert [call["runner"] for call in calls] == ["deepeyes", "swe"]
    assert [call["raw_prompt"] for call in calls] == [
        [{"role": "user", "content": "sample 0"}],
        [{"role": "user", "content": "sample 1"}],
    ]
    assert all(call["base_url"].endswith("/v1") for call in calls)
    assert [call["sample_index"] for call in calls] == [0, 1]
    runner_tools_kwargs = [
        {key: value for key, value in call["kwargs"]["tools_kwargs"].items() if key != "_trace_identity"}
        for call in calls
    ]
    assert runner_tools_kwargs == [{"tool": 0}, {"tool": 1}]
    assert all("gateway_manager" not in call["kwargs"] for call in calls)


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_ray_agent_runner_returns_task_result():
    runtime = _FakeGatewayManager({"session-sample-0-rollout-0": [_trajectory()]})
    framework = await _build_framework_with_agent_runners(
        agent_runners={
            "runner": {
                "runner_fqn": "tests.uni_agent.support.typed_result_runner",
                "dispatch_mode": "ray_task",
            }
        },
        gateway_manager=runtime,
    )

    trajectories, _ = await framework._run_agent_episode(
        sample_fields={"raw_prompt": [], "uid": "uid-0"},
        sample_index=0,
        session_index=0,
        global_steps=7,
        runner_name="runner",
        runner_config=framework.runner_registry["runner"],
        sampling_params={},
    )

    assert trajectories[0].reward_score == 0.75
    assert trajectories[0].reward_metrics == {"acc": 1.0}
    assert trajectories[0].finished is False


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_framework_rejects_invalid_agent_runner_result():
    async def invalid_result_runner(**kwargs):
        return {"reward": 0.5, "finished": True}

    runtime = _FakeGatewayManager({"session-sample-0-rollout-0": [_trajectory()]})
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(invalid_result_runner)},
        gateway_manager=runtime,
    )

    with pytest.raises(TypeError, match="Agent runner 'runner' must return TaskResult"):
        await framework._run_agent_episode(
            sample_fields={"raw_prompt": [], "uid": "uid-0"},
            sample_index=0,
            session_index=0,
            global_steps=7,
            runner_name="runner",
            runner_config=framework.runner_registry["runner"],
            sampling_params={},
        )


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_none_agent_runner_result_uses_empty_task_result_for_trajectory_scoring():
    class _ComputeScoreRemote:
        def __init__(self):
            self.calls = []

        async def remote(self, data):
            self.calls.append(data)
            return {"reward_score": 0.42, "reward_extra_info": {"trajectory_score": 0.42}}

    class _Worker:
        def __init__(self):
            self.compute_score = _ComputeScoreRemote()

    async def trajectory_only_runner(**kwargs):
        pass

    worker = _Worker()
    runtime = _FakeGatewayManager({"session-sample-0-rollout-0": [_trajectory()]})
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(trajectory_only_runner)},
        gateway_manager=runtime,
        reward_loop_worker_handles=[worker],
    )

    trajectories, _ = await framework._run_agent_episode(
        sample_fields={"raw_prompt": [], "uid": "uid-0"},
        sample_index=0,
        session_index=0,
        global_steps=7,
        runner_name="runner",
        runner_config=framework.runner_registry["runner"],
        sampling_params={},
    )

    runner_reward_info = worker.compute_score.calls[0].non_tensor_batch["extra_info"][0]["runner_reward_info"]
    assert runner_reward_info == {"reward": None, "reward_valid": True, "metrics": {}, "reward_context": {}}
    assert trajectories[0].reward_score == 0.42
    assert trajectories[0].reward_metrics == {"trajectory_score": 0.42}


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_runner_reward_is_used_without_custom_scorer_even_when_worker_exists():
    class _ComputeScoreRemote:
        def __init__(self):
            self.calls = []

        async def remote(self, data):
            self.calls.append(data)
            return {"reward_score": 0.25, "reward_extra_info": {"scorer": "default"}}

    class _Worker:
        def __init__(self):
            self.compute_score = _ComputeScoreRemote()

    async def result_runner(**kwargs):
        return TaskResult(reward=0.75, accuracy=0.5, finished=True)

    worker = _Worker()
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(result_runner)},
        gateway_manager=_FakeGatewayManager({"session-sample-0-rollout-0": [_trajectory()]}),
        reward_loop_worker_handles=[worker],
    )

    trajectories, _ = await framework._run_agent_episode(
        sample_fields={"raw_prompt": [], "uid": "uid-0"},
        sample_index=0,
        session_index=0,
        global_steps=7,
        runner_name="runner",
        runner_config=framework.runner_registry["runner"],
        sampling_params={},
    )

    assert worker.compute_score.calls == []
    assert trajectories[0].reward_score == 0.75
    assert trajectories[0].reward_metrics == {"acc": 0.5}
    assert trajectories[0].finished is True


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("reward", [0.75, None], ids=["runner-reward", "no-reward"])
async def test_postprocessor_task_result_is_isolated_from_runner_and_tq(reward, fake_tq):
    _POSTPROCESSOR_CALLS.clear()
    task_result = TaskResult(
        reward=reward,
        accuracy=0.5,
        finished=False,
        extra_info={"nested": {"values": [1]}, "tags": {"test"}},
    )
    original = deepcopy(task_result)

    async def result_runner(**kwargs):
        return task_result

    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(result_runner)},
        gateway_manager=_FakeGatewayManager({"session-sample-0-rollout-0": [_trajectory()]}),
        trajectory_postprocessor_fqn=f"{__name__}._mutating_task_result_postprocessor",
    )

    await framework.generate_sequences(_build_prompts(count=1, global_steps=7))

    processed, copied_result = _POSTPROCESSOR_CALLS[0]
    assert copied_result is not task_result
    assert copied_result.extra_info["nested"]["values"] == [1, -1]
    assert copied_result.extra_info["tags"] == original.extra_info["tags"]
    assert task_result == original
    assert [(traj.reward_score, traj.reward_metrics, traj.finished) for traj in processed] == [
        (reward, {"acc": 0.5}, False)
    ]
    fields = fake_tq.batch_puts[0]["fields"]
    assert tu.get(fields, "extra_fields")[0]["reward_extra_info"] == {"acc": 0.5}
    assert fields["rm_scores"][0].sum().item() == (reward or 0.0)


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_reward_worker_processes_runner_reward_info_and_owns_final_metrics():
    class _ComputeScoreRemote:
        def __init__(self):
            self.calls = []

        async def remote(self, data):
            self.calls.append(data)
            return {"reward_score": 0.42, "reward_extra_info": {"acc": 0.25, "format": 0.8}}

    class _Worker:
        def __init__(self):
            self.compute_score = _ComputeScoreRemote()

    async def result_runner(**kwargs):
        return TaskResult(
            reward=0.5,
            accuracy=1.0,
            finished=True,
            extra_info={"case_id": "case-1", "nested": {"values": [1]}},
        )

    worker = _Worker()
    runtime = _FakeGatewayManager({"session-sample-0-rollout-0": [_trajectory()]})
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(result_runner)},
        gateway_manager=runtime,
        reward_loop_worker_handles=[worker],
        reward_config={"custom_reward_function": {"path": "pkg://custom_reward.py"}},
        trajectory_postprocessor_fqn=f"{__name__}._mutating_task_result_postprocessor",
    )

    trajectories, _ = await framework._run_agent_episode(
        sample_fields={"raw_prompt": [], "uid": "uid-0", "extra_info": {"index": 3}},
        sample_index=0,
        session_index=0,
        global_steps=7,
        runner_name="runner",
        runner_config=framework.runner_registry["runner"],
        sampling_params={},
    )

    assert worker.compute_score.calls[0].non_tensor_batch["extra_info"].tolist() == [
        {
            "index": 3,
            "runner_reward_info": {
                "reward": 0.5,
                "reward_valid": True,
                "metrics": {"acc": 1.0},
                "reward_context": {"case_id": "case-1", "nested": {"values": [1]}},
            },
        }
    ]
    assert trajectories[0].reward_score == 0.42
    assert trajectories[0].reward_metrics == {"acc": 0.25, "format": 0.8}
    assert trajectories[0].finished is True


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("runner_reward", "custom_reward_path"),
    [
        (0.5, None),
        (None, None),
        (0.5, "pkg://custom_reward.py"),
    ],
)
async def test_streaming_worker_is_used_when_runner_reward_missing_or_custom_scorer_configured(
    runner_reward,
    custom_reward_path,
):
    class _ComputeScoreRemote:
        async def remote(self, data):
            return {"reward_score": 0.25}

    class _Worker:
        compute_score = _ComputeScoreRemote()

    async def result_runner(**kwargs):
        return TaskResult(reward=runner_reward)

    runtime = _FakeGatewayManager(
        {
            "session-sample-0-rollout-0": [_trajectory()],
            "session-sample-1-rollout-0": [_trajectory()],
        }
    )
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(result_runner)},
        gateway_manager=runtime,
        reward_loop_worker_handles=[_Worker()],
        reward_config={"custom_reward_function": {"path": custom_reward_path}},
    )

    for sample_index in range(2):
        trajectories, _ = await framework._run_agent_episode(
            sample_fields={"raw_prompt": [], "uid": f"uid-{sample_index}"},
            sample_index=sample_index,
            session_index=0,
            global_steps=7,
            runner_name="runner",
            runner_config=framework.runner_registry["runner"],
            sampling_params={},
        )
        if runner_reward is not None and custom_reward_path is None:
            assert trajectories[0].reward_score == runner_reward
        elif custom_reward_path is not None:
            assert trajectories[0].reward_score == 0.25
        else:
            assert trajectories[0].reward_score == 0.25


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reward_extra_info", "error_match"),
    [
        ([], "reward_extra_info must be a dict"),
        ({1: 0.1}, "reward_extra_info keys must be strings"),
        ({"reward": 0.1}, "key 'reward' is reserved"),
    ],
)
async def test_reward_worker_rejects_invalid_reward_extra_info(reward_extra_info, error_match):
    class _ComputeScoreRemote:
        async def remote(self, data):
            return {"reward_score": 0.42, "reward_extra_info": reward_extra_info}

    class _Worker:
        compute_score = _ComputeScoreRemote()

    async def result_runner(**kwargs):
        return TaskResult()

    runtime = _FakeGatewayManager({"session-sample-0-rollout-0": [_trajectory()]})
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(result_runner)},
        gateway_manager=runtime,
        reward_loop_worker_handles=[_Worker()],
    )

    with pytest.raises(ValueError, match=error_match):
        await framework._run_agent_episode(
            sample_fields={"raw_prompt": [], "uid": "uid-0"},
            sample_index=0,
            session_index=0,
            global_steps=7,
            runner_name="runner",
            runner_config=framework.runner_registry["runner"],
            sampling_params={},
        )


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_reward_worker_accepts_structured_reward_extra_info():
    class _ComputeScoreRemote:
        async def remote(self, data):
            return {
                "reward_score": 0.42,
                "reward_extra_info": {
                    "pred": "A",
                    "reasoning": "matched",
                    "trace": [0.1, 0.2],
                },
            }

    class _Worker:
        compute_score = _ComputeScoreRemote()

    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
        gateway_manager=_FakeGatewayManager({"session-sample-0-rollout-0": [_trajectory()]}),
        reward_loop_worker_handles=[_Worker()],
    )

    trajectories, _ = await framework._run_agent_episode(
        sample_fields={"raw_prompt": [], "uid": "uid-0"},
        sample_index=0,
        session_index=0,
        global_steps=7,
        runner_name="runner",
        runner_config=framework.runner_registry["runner"],
        sampling_params={},
    )

    assert trajectories[0].reward_metrics == {
        "pred": "A",
        "reasoning": "matched",
        "trace": [0.1, 0.2],
    }


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_reward_worker_rejects_non_finite_score():
    class _ComputeScoreRemote:
        async def remote(self, data):
            return {"reward_score": "nan"}

    class _Worker:
        compute_score = _ComputeScoreRemote()

    runtime = _FakeGatewayManager({"session-sample-0-rollout-0": [_trajectory()]})
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
        gateway_manager=runtime,
        reward_loop_worker_handles=[_Worker()],
    )

    with pytest.raises(ValueError, match="reward_score must be finite"):
        await framework._run_agent_episode(
            sample_fields={"raw_prompt": [], "uid": "uid-0"},
            sample_index=0,
            session_index=0,
            global_steps=7,
            runner_name="runner",
            runner_config=framework.runner_registry["runner"],
            sampling_params={},
        )


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_metrics_survive_without_any_reward_source():
    async def result_runner(**kwargs):
        return TaskResult(reward=None, accuracy=1.0, finished=None)

    runtime = _FakeGatewayManager({"session-sample-0-rollout-0": [_trajectory()]})
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(result_runner)},
        gateway_manager=runtime,
    )

    trajectories, _ = await framework._run_agent_episode(
        sample_fields={"raw_prompt": [], "uid": "uid-0"},
        sample_index=0,
        session_index=0,
        global_steps=7,
        runner_name="runner",
        runner_config=framework.runner_registry["runner"],
        sampling_params={},
    )

    assert trajectories[0].reward_score is None
    assert trajectories[0].reward_metrics == {"acc": 1.0}


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("dispatch_mode", ["inline_async", "ray_task"])
async def test_framework_and_runner_logs_share_one_session_directory(tmp_path, fake_tq, dispatch_mode):
    runtime = _FakeGatewayManager({"session-sample-0-rollout-0": [_trajectory()]})
    runner_config = (
        _inline_runner_config(logging_runner)
        if dispatch_mode == "inline_async"
        else {
            "runner_fqn": "tests.uni_agent.support.logging_runner",
            "dispatch_mode": "ray_task",
        }
    )
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": runner_config},
        gateway_manager=runtime,
        log_dir=str(tmp_path),
    )

    await framework.generate_sequences(_build_prompts(count=1, global_steps=12))

    step_dir = tmp_path / "step_12"
    session_dirs = list(step_dir.iterdir())
    assert len(session_dirs) == 1
    assert session_dirs[0].name.startswith("session-sample-0-rollout-0-")

    framework_log = session_dirs[0] / "framework.log"
    task_log = session_dirs[0] / "task.log"
    for _ in range(50):
        if task_log.exists() and "runner task log" in task_log.read_text():
            parent_log = framework_log if dispatch_mode == "ray_task" else task_log
            if parent_log.exists() and "session session-sample-0-rollout-0-" in parent_log.read_text():
                break
        await asyncio.sleep(0.02)

    assert "runner task log" in task_log.read_text()
    if dispatch_mode == "ray_task":
        assert "session session-sample-0-rollout-0-" in framework_log.read_text()
    else:
        assert not framework_log.exists()
        assert "session session-sample-0-rollout-0-" in task_log.read_text()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_framework_logs_and_persists_trajectory_observability(tmp_path, fake_tq):
    runtime = _FakeGatewayManager(
        {
            "session-sample-0-rollout-0": [
                _trajectory(extra_fields={"num_coalesced_requests": 2}),
                _trajectory(extra_fields={"rollback_count": 1, "rollback_dropped_trainable_tokens_total": 3}),
            ]
        }
    )
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(logging_runner)},
        gateway_manager=runtime,
        log_dir=str(tmp_path),
    )

    await framework.generate_sequences(_build_prompts(count=1, global_steps=12))

    session_dir = next((tmp_path / "step_12").iterdir())
    task_log = (session_dir / "task.log").read_text()
    trajectory_lines = [line for line in task_log.splitlines() if "turns=" in line]
    assert "coalesced_waiters=2 rollback_count=0" in trajectory_lines[0]
    assert "coalesced_waiters=0 rollback_count=1 rollback_dropped_trainable_tokens=3" in trajectory_lines[1]
    trajectory_summary = json.loads((session_dir / "trajectory.json").read_text())
    assert trajectory_summary["trajectories"][0]["num_coalesced_requests"] == 2
    assert trajectory_summary["trajectories"][1]["rollback_count"] == 1
    assert trajectory_summary["trajectories"][1]["rollback_dropped_trainable_tokens_total"] == 3
    fields = fake_tq.batch_puts[0]["fields"]
    assert fields["extra_fields"][0]["num_coalesced_requests"] == 2
    assert "rollback_count" not in fields["extra_fields"][0]
    assert fields["extra_fields"][1]["rollback_count"] == 1
    assert "num_coalesced_requests" not in fields["extra_fields"][1]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_validation_logs_omit_global_step_directory(tmp_path, fake_tq):
    runtime = _FakeGatewayManager({"session-sample-0-rollout-0": [_trajectory()]})
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(logging_runner)},
        gateway_manager=runtime,
        log_dir=str(tmp_path),
    )

    await framework.generate_sequences(_build_prompts(count=1, global_steps=None, validate=True))

    session_dirs = list(tmp_path.iterdir())
    assert len(session_dirs) == 1
    assert session_dirs[0].name.startswith("session-sample-0-rollout-0-")
    assert (session_dirs[0] / "task.log").exists()

    batch = fake_tq.batch_puts[0]
    assert batch["partition_id"] == "val"
    assert batch["tags"][0]["global_steps"] is None
    assert tu.get(batch["fields"], "global_steps") == [None]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_validation_logs_keep_provided_global_step(tmp_path, fake_tq):
    runtime = _FakeGatewayManager({"session-sample-0-rollout-0": [_trajectory()]})
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
        gateway_manager=runtime,
        log_dir=str(tmp_path),
    )

    await framework.generate_sequences(_build_prompts(count=1, global_steps=12, validate=True))

    session_dirs = list((tmp_path / "step_12").iterdir())
    assert len(session_dirs) == 1
    assert session_dirs[0].name.startswith("session-sample-0-rollout-0-")

    batch = fake_tq.batch_puts[0]
    assert batch["partition_id"] == "val"
    assert batch["tags"][0]["global_steps"] == 12
    assert tu.get(batch["fields"], "global_steps") == [12]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_training_requires_global_steps(fake_tq):
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
        gateway_manager=_FakeGatewayManager({}),
    )

    with pytest.raises(ValueError, match=r"prompts\['global_steps'\] for training"):
        await framework.generate_sequences(_build_prompts(count=1, global_steps=None))


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("validate", "do_sample", "expected_sampling_params"),
    [
        (
            False,
            None,
            {
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
                "repetition_penalty": 1.0,
                "logprobs": True,
            },
        ),
        (
            True,
            None,
            {
                "temperature": 0,
                "top_p": 0.95,
                "top_k": -1,
                "repetition_penalty": 1.0,
                "logprobs": True,
            },
        ),
        (
            False,
            False,
            {
                "temperature": 0,
                "top_p": 1.0,
                "top_k": -1,
                "repetition_penalty": 1.0,
                "logprobs": True,
            },
        ),
    ],
)
async def test_framework_binds_sampling_defaults_to_gateway_sessions(
    fake_tq,
    validate,
    do_sample,
    expected_sampling_params,
):
    runtime = _FakeGatewayManager({"session-sample-0-rollout-0": [_trajectory()]})
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
        gateway_manager=runtime,
    )

    await framework.generate_sequences(
        _build_prompts(
            count=1,
            validate=validate,
            do_sample=do_sample,
        )
    )

    assert [kwargs["sampling_params"] for kwargs in runtime.created_session_kwargs] == [expected_sampling_params]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_generate_sequences_writes_tq_schema_for_each_session(monkeypatch, fake_tq):
    """Full ``generate_sequences`` path writes one TQ batch per successful
    session and trainer-compatible trajectory fields."""
    runtime = _FakeGatewayManager(
        {
            "session-sample-0-rollout-0": [
                _trajectory(
                    response_logprobs=[-0.1, -0.2],
                    routed_experts=np.array(
                        [
                            [[0, 1], [2, 3]],
                            [[4, 5], [6, 7]],
                            [[8, 9], [10, 11]],
                        ],
                        dtype=np.uint8,
                    ),
                    extra_fields={"materialization_reason": "max_trajectory_length"},
                )
            ],
            "session-sample-0-rollout-1": [_trajectory(response_logprobs=[-0.3, -0.4])],
        }
    )

    # Nonzero score proves reward_score lands on the final response token.
    async def fake_score(self, trajectories, sample_fields, task_result):
        score = float(sample_fields["extra_info"]["index"] + 0.25)
        return [(score, {})] * len(trajectories)

    monkeypatch.setattr(GatewayAgentFramework, "_score_trajectories", fake_score)

    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
        gateway_manager=runtime,
        reward_loop_worker_handles=["sentinel"],
        n=2,
        val_n=2,
    )

    await framework.generate_sequences(_build_prompts(count=1, global_steps=7))

    # Each session writes its trajectories as soon as it finishes, so write order follows completion order.
    batch_puts = sorted(fake_tq.batch_puts, key=lambda put: put["keys"])
    assert [put["keys"] for put in batch_puts] == [["uid-0_0_0"], ["uid-0_1_0"]]
    assert fake_tq.puts == [
        {"key": "uid-0", "partition_id": "train", "tag": {"status": status}} for status in ("running", "finished")
    ]

    first = batch_puts[0]
    fields = first["fields"]
    assert first["partition_id"] == "train"
    tag = first["tags"][0]
    assert {
        key: tag[key]
        for key in (
            "global_steps",
            "status",
            "prompt_len",
            "response_len",
            "seq_len",
            "uid",
            "materialization_reason",
        )
    } == {
        "global_steps": 7,
        "status": "success",
        "prompt_len": 2,
        "response_len": 2,
        "seq_len": 4,
        "uid": "uid-0",
        "materialization_reason": "max_trajectory_length",
    }
    assert "finished" not in tag
    assert "length_truncated" not in tag
    assert "traj_exit_reason" not in tag
    assert "materialization_reason" not in fields
    # No gateway-reported weight version, so both fall back to the dataloader step.
    assert (tag["min_global_steps"], tag["max_global_steps"]) == (7, 7)
    assert fields["input_ids"].is_nested
    assert fields["response_mask"].is_nested
    assert fields["position_ids"].is_nested
    assert fields["routed_experts"].is_nested
    assert fields["routed_experts"].dtype == torch.uint8
    assert fields["prompts"][0].tolist() == [10, 11]
    assert fields["responses"][0].tolist() == [20, 21]
    assert fields["response_mask"][0].tolist() == [1, 1]
    assert fields["loss_mask"][0].tolist() == [1, 1]
    assert fields["input_ids"][0].tolist() == [10, 11, 20, 21]
    assert fields["attention_mask"][0].tolist() == [1, 1, 1, 1]
    assert fields["position_ids"][0].tolist() == [0, 1, 2, 3]
    assert fields["routed_experts"][0].tolist() == [
        [[0, 1], [2, 3]],
        [[4, 5], [6, 7]],
        [[8, 9], [10, 11]],
        [[0, 0], [0, 0]],
    ]
    assert fields["rollout_log_probs"][0].tolist() == pytest.approx([-0.1, -0.2])
    assert fields["rm_scores"][0].tolist() == [0.0, 0.25]
    assert tu.get(fields, "multi_modal_inputs") == [{}]
    assert tu.get(fields, "uid") == ["uid-0"]
    assert tu.get(fields, "raw_prompt") == [[{"role": "user", "content": "sample 0"}]]
    assert tu.get(fields, "data_source") == ["deepeyes"]
    assert tu.get(fields, "reward_model") == [{"ground_truth": "answer-0"}]
    assert tu.get(fields, "extra_info") == [{"index": 0}]
    assert tu.get(fields, "tools_kwargs") == [{"tool": 0}]
    assert tu.get(fields, "agent_name") == ["deepeyes"]
    assert tu.get(fields, "session_id") == [0]
    assert tu.get(fields, "global_steps") == [7]
    assert fields["num_turns"].tolist() == [2]
    assert "multi_modal_data" not in fields.keys()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_generate_sequences_masks_unfinished_trajectory_without_dropping_it(fake_tq):
    async def unfinished_runner(**kwargs):
        return TaskResult(reward=0.5, finished=False)

    runtime = _FakeGatewayManager(
        {
            "session-sample-0-rollout-0": [
                _trajectory(
                    response_ids=[20, 21, 22],
                    response_mask=[1, 0, 1],
                    extra_fields={
                        "response_mask": torch.ones(3, dtype=torch.long),
                        "loss_mask": torch.ones(3, dtype=torch.long),
                    },
                )
            ]
        }
    )
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(unfinished_runner)},
        gateway_manager=runtime,
        mask_unfinished_episode=True,
    )

    await framework.generate_sequences(_build_prompts(count=1, global_steps=7))

    batch = fake_tq.batch_puts[0]
    assert batch["keys"] == ["uid-0_0_0"]
    assert batch["fields"]["responses"][0].tolist() == [20, 21, 22]
    assert batch["fields"]["response_mask"][0].tolist() == [0, 0, 0]
    assert batch["fields"]["loss_mask"][0].tolist() == [0, 0, 0]
    assert batch["fields"]["rm_scores"][0].tolist() == [0.0, 0.0, 0.5]
    assert batch["tags"][0]["status"] == "success"
    assert "finished" not in batch["tags"][0]
    assert "finished" not in batch["fields"].keys()
    assert fake_tq.puts == [
        {"key": "uid-0", "partition_id": "train", "tag": {"status": status}} for status in ("running", "finished")
    ]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_unfinished_trajectory_remains_trainable_when_masking_is_disabled(fake_tq):
    async def unfinished_runner(**kwargs):
        return TaskResult(reward=0.5, finished=False)

    runtime = _FakeGatewayManager(
        {
            "session-sample-0-rollout-0": [
                _trajectory(
                    response_ids=[20, 21],
                    response_mask=[1, 1],
                )
            ]
        }
    )
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(unfinished_runner)},
        gateway_manager=runtime,
    )

    await framework.generate_sequences(_build_prompts(count=1, global_steps=7))

    batch = fake_tq.batch_puts[0]
    assert batch["fields"]["response_mask"][0].tolist() == [1, 1]
    assert batch["fields"]["loss_mask"][0].tolist() == [1, 1]
    assert "finished" not in batch["tags"][0]
    assert "finished" not in batch["fields"].keys()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_masking_keeps_trajectory_trainable_when_completion_metadata_is_missing(fake_tq):
    async def unknown_completion_runner(**kwargs):
        return TaskResult(reward=0.5, finished=None)

    runtime = _FakeGatewayManager(
        {
            "session-sample-0-rollout-0": [
                _trajectory(
                    response_ids=[20, 21],
                    response_mask=[1, 0],
                )
            ]
        }
    )
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(unknown_completion_runner)},
        gateway_manager=runtime,
        mask_unfinished_episode=True,
    )

    await framework.generate_sequences(_build_prompts(count=1, global_steps=7))

    batch = fake_tq.batch_puts[0]
    assert batch["fields"]["response_mask"][0].tolist() == [1, 0]
    assert batch["fields"]["loss_mask"][0].tolist() == [1, 0]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_generate_sequences_reports_unfinished_episode_count(fake_tq, caplog):
    # A session materializing two trajectories is still one episode: completion is
    # session-level metadata copied onto every trajectory it produced.
    async def unfinished_runner(**kwargs):
        return TaskResult(reward=0.5, finished=False)

    runtime = _FakeGatewayManager(
        {
            "session-sample-0-rollout-0": [
                _trajectory(),
                _trajectory(),
            ]
        }
    )
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(unfinished_runner)},
        gateway_manager=runtime,
        mask_unfinished_episode=True,
    )

    with caplog.at_level(logging.INFO, logger="uni_agent.framework.framework"):
        await framework.generate_sequences(_build_prompts(count=1, global_steps=7))

    assert "num_success_outputs=2" in caplog.text
    assert "num_unfinished_episodes=1" in caplog.text


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_tq_nests_acc_under_reward_extra_info(fake_tq):
    async def scored_runner(**kwargs):
        return TaskResult(reward=0.5, accuracy=1.0, finished=True)

    runtime = _FakeGatewayManager({"session-sample-0-rollout-0": [_trajectory()]})
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(scored_runner)},
        gateway_manager=runtime,
    )

    await framework.generate_sequences(_build_prompts(count=1, global_steps=None, validate=True))

    fields = fake_tq.batch_puts[0]["fields"]
    assert "reward_extra_info" not in fields.keys()
    extra_fields = tu.get(fields, "extra_fields")
    assert extra_fields == [
        {
            "reward_extra_info": {"acc": 1.0},
            "runner_reward_info": {"reward": 0.5, "reward_valid": True, "metrics": {"acc": 1.0}, "reward_context": {}},
        }
    ]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_framework_rejects_non_boolean_masking_config():
    with pytest.raises(ValueError, match="mask_unfinished_episode must be a bool"):
        await _build_framework_with_agent_runners(
            agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
            gateway_manager=_FakeGatewayManager({}),
            mask_unfinished_episode="true",  # type: ignore[arg-type]
        )


@pytest.mark.cpu
@pytest.mark.level0
def test_align_routed_experts_preserves_backend_dtype():
    aligned = _align_routed_experts(np.array([[[256, 511]]], dtype=np.uint16), seq_len=2)

    assert aligned is not None
    assert aligned.dtype == torch.uint16
    assert aligned.tolist() == [[[256, 511]], [[0, 0]]]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_generate_sequences_batches_length_trajectory_before_normal_trajectory(fake_tq):
    """Keep length metadata in tags when mixed trajectories share one TQ batch."""
    runtime = _FakeGatewayManager(
        {
            "session-sample-0-rollout-0": [
                _trajectory(
                    response_ids=[20],
                    extra_fields={"materialization_reason": "max_trajectory_length"},
                ),
                _trajectory(response_ids=[21]),
            ]
        }
    )
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
        gateway_manager=runtime,
    )

    await framework.generate_sequences(_build_prompts(count=1, global_steps=8))

    assert len(fake_tq.batch_puts) == 1
    batch = fake_tq.batch_puts[0]
    assert batch["keys"] == ["uid-0_0_0", "uid-0_0_1"]
    assert batch["tags"][0]["materialization_reason"] == "max_trajectory_length"
    assert "materialization_reason" not in batch["tags"][1]
    assert "materialization_reason" not in batch["fields"].keys()
    assert batch["fields"]["responses"][0].tolist() == [20]
    assert batch["fields"]["responses"][1].tolist() == [21]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_generate_sequences_selects_longest_model_token_trajectory(fake_tq):
    runtime = _FakeGatewayManager(
        {
            "session-sample-0-rollout-0": [
                _trajectory(
                    response_ids=[20, 21, 22, 23, 24, 25],
                    response_mask=[1, 0, 0, 0, 0, 0],
                    num_turns=10,
                ),
                _trajectory(
                    response_ids=[30, 31, 32],
                    response_mask=[1, 1, 1],
                    num_turns=2,
                ),
            ]
        }
    )
    framework = await _build_framework_with_agent_runners(
        agent_runners={
            "runner": _inline_runner_config(
                _async_noop_runner,
                trajectory_selection="longest",
            )
        },
        gateway_manager=runtime,
    )

    await framework.generate_sequences(_build_prompts(count=1, global_steps=8))

    assert len(fake_tq.batch_puts) == 1
    batch = fake_tq.batch_puts[0]
    assert batch["keys"] == ["uid-0_0_0"]
    assert batch["fields"]["responses"][0].tolist() == [30, 31, 32]
    assert batch["fields"]["response_mask"][0].tolist() == [1, 1, 1]
    assert batch["fields"]["num_turns"].tolist() == [2]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_framework_rejects_unknown_trajectory_selection(fake_tq):
    with pytest.raises(ValueError, match="Unknown trajectory selection"):
        await _build_framework_with_agent_runners(
            agent_runners={
                "runner": _inline_runner_config(
                    _async_noop_runner,
                    trajectory_selection="shortest",
                )
            },
            gateway_manager=_FakeGatewayManager({}),
        )


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_trajectory_postprocessor_applies_kwargs_before_scoring_and_tq(monkeypatch, fake_tq):
    _POSTPROCESSOR_CALLS.clear()
    runtime = _FakeGatewayManager(
        {
            "session-sample-0-rollout-0": [
                _trajectory(response_ids=[20]),
                _trajectory(response_ids=[30]),
            ]
        }
    )
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
        gateway_manager=runtime,
        reward_loop_worker_handles=["sentinel"],
        trajectory_postprocessor_fqn=f"{__name__}._recording_trajectory_postprocessor",
        trajectory_postprocessor_kwargs={"policy": {"thresholds": [1, 2]}},
    )

    scored_responses = []

    async def score_processed_trajectories(trajectories, sample_fields, task_result):
        scored_responses.extend(trajectory.response_ids for trajectory in trajectories)
        return [(0.5, {}) for _ in trajectories]

    monkeypatch.setattr(framework, "_score_trajectories", score_processed_trajectories)

    await framework.generate_sequences(_build_prompts(count=1, global_steps=8))

    assert len(_POSTPROCESSOR_CALLS) == 1
    processed_input, policy = _POSTPROCESSOR_CALLS[0]
    assert isinstance(processed_input, tuple)
    assert policy == {"thresholds": [1, 2]}
    assert scored_responses == [[30], [20]]

    fields = fake_tq.batch_puts[0]["fields"]
    assert [response.tolist() for response in fields["responses"]] == [[30], [20]]
    assert [score.tolist() for score in fields["rm_scores"]] == [[0.5], [0.5]]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_async_trajectory_postprocessor_is_awaited(fake_tq):
    runtime = _FakeGatewayManager(
        {
            "session-sample-0-rollout-0": [
                _trajectory(response_ids=[20]),
                _trajectory(response_ids=[30]),
            ]
        }
    )
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
        gateway_manager=runtime,
        trajectory_postprocessor_fqn=f"{__name__}._async_trajectory_postprocessor",
    )

    await framework.generate_sequences(_build_prompts(count=1, global_steps=8))

    assert fake_tq.batch_puts[0]["keys"] == ["uid-0_0_0"]
    assert fake_tq.batch_puts[0]["fields"]["responses"][0].tolist() == [30]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("postprocessor_name", "error_type", "error_message"),
    [
        ("_tuple_trajectory_postprocessor", TypeError, r"must return list\[Trajectory\], got tuple"),
        ("_invalid_item_trajectory_postprocessor", TypeError, "returned a non-Trajectory item"),
    ],
)
async def test_trajectory_postprocessor_reports_invalid_extensions(
    postprocessor_name,
    error_type,
    error_message,
):
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
        gateway_manager=_FakeGatewayManager({}),
        trajectory_postprocessor_fqn=f"{__name__}.{postprocessor_name}",
    )

    with pytest.raises(error_type, match=error_message):
        await framework._apply_trajectory_postprocessor([_trajectory()], TaskResult())


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["finished", "reward_score", "reward_metrics"])
async def test_trajectory_postprocessor_rejects_dropped_finalized_fields(field):
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
        gateway_manager=_FakeGatewayManager({}),
        trajectory_postprocessor_fqn=f"{__name__}._dropping_finalized_field_postprocessor",
        trajectory_postprocessor_kwargs={"field": field},
    )

    with pytest.raises(ValueError, match="must preserve finalized reward fields"):
        await framework._apply_trajectory_postprocessor(
            [_trajectory(reward_score=0.5, reward_metrics={"acc": 1.0}, finished=False)], TaskResult()
        )


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_framework_rejects_non_callable_trajectory_postprocessor():
    with pytest.raises(TypeError, match="must resolve to a callable"):
        await _build_framework_with_agent_runners(
            agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
            gateway_manager=_FakeGatewayManager({}),
            trajectory_postprocessor_fqn=f"{__name__}._NOT_CALLABLE_POSTPROCESSOR",
        )


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("postprocessor_fqn", "postprocessor_kwargs", "error_type", "error_message"),
    [
        ("   ", None, ValueError, "trajectory_postprocessor_fqn must be a non-empty string"),
        (123, None, ValueError, "trajectory_postprocessor_fqn must be a non-empty string"),
        (None, {"enabled": True}, ValueError, "requires trajectory_postprocessor_fqn"),
        (f"{__name__}._recording_trajectory_postprocessor", [1], TypeError, "must be a mapping"),
    ],
)
async def test_framework_rejects_invalid_trajectory_postprocessor_config(
    postprocessor_fqn,
    postprocessor_kwargs,
    error_type,
    error_message,
):
    with pytest.raises(error_type, match=error_message):
        await _build_framework_with_agent_runners(
            agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
            gateway_manager=_FakeGatewayManager({}),
            trajectory_postprocessor_fqn=postprocessor_fqn,
            trajectory_postprocessor_kwargs=postprocessor_kwargs,
        )


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_generate_sequences_keeps_successful_sessions_when_one_session_fails(fake_tq):
    """A failed rollout session aborts only that session; other successful
    sessions for the same prompt are still finalized and written to TQ."""
    runtime = _FakeGatewayManager(
        {
            "session-sample-0-rollout-0": [_trajectory()],
            "session-sample-0-rollout-1": [_trajectory()],
        }
    )

    async def agent_runner(*, raw_prompt, session, sample_index, tools_kwargs, **kwargs):
        assert fake_tq.puts == [{"key": "uid-0", "partition_id": "train", "tag": {"status": "running"}}]
        if session.session_id.startswith("session-sample-0-rollout-1-"):
            raise RuntimeError("gateway failed once")
        return TaskResult()

    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(agent_runner)},
        gateway_manager=runtime,
        n=2,
        val_n=2,
    )

    await framework.generate_sequences(_build_prompts(count=1, global_steps=8))

    assert fake_tq.batch_puts[0]["keys"] == ["uid-0_0_0"]
    assert fake_tq.puts == [
        {"key": "uid-0", "partition_id": "train", "tag": {"status": status}} for status in ("running", "finished")
    ]
    assert len(runtime.aborted_sessions) == 1
    assert runtime.aborted_sessions[0].startswith("session-sample-0-rollout-1-")


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_generate_sequences_marks_prompt_failure_when_all_sessions_fail(fake_tq):
    """Filtering every session to empty marks the uid failed and raises."""
    runtime = _FakeGatewayManager(
        {
            "session-sample-0-rollout-0": [_trajectory()],
            "session-sample-0-rollout-1": [_trajectory()],
        }
    )

    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
        gateway_manager=runtime,
        trajectory_postprocessor_fqn=f"{__name__}._empty_trajectory_postprocessor",
        n=1,
        val_n=2,
    )

    with pytest.raises(RuntimeError, match="All rollouts failed at global_steps=9"):
        await framework.generate_sequences(_build_prompts(count=1, global_steps=9, validate=True))

    assert fake_tq.batch_puts == []
    assert fake_tq.puts == [
        {"key": "uid-0", "partition_id": "val", "tag": {"status": status}} for status in ("running", "failure")
    ]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_generate_sequences_omits_missing_rollout_log_probs(fake_tq):
    """Missing backend logprobs are omitted while reward scores remain zero-filled."""
    runtime = _FakeGatewayManager({"session-sample-0-rollout-0": [_trajectory(response_logprobs=None)]})

    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
        gateway_manager=runtime,
        n=1,
        val_n=1,
    )

    await framework.generate_sequences(_build_prompts(count=1, global_steps=10))

    fields = fake_tq.batch_puts[0]["fields"]
    assert fields["rm_scores"][0].tolist() == [0.0, 0.0]
    assert "rollout_log_probs" not in fields


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_generate_sequences_keeps_other_prompts_when_one_prompt_fails(fake_tq):
    """Prompt-level failures are isolated: one uid can fail while another uid
    in the same batch still writes successful output."""
    runtime = _FakeGatewayManager(
        {
            "session-sample-1-rollout-0": [_trajectory()],
        }
    )

    async def agent_runner(*, sample_index, **kwargs):
        if sample_index == 0:
            raise RuntimeError("prompt 0 exploded")
        return TaskResult()

    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(agent_runner)},
        gateway_manager=runtime,
        n=1,
        val_n=1,
    )

    await framework.generate_sequences(_build_prompts(count=2, global_steps=11))

    assert [put["keys"] for put in fake_tq.batch_puts] == [["uid-1_0_0"]]
    assert sorted(fake_tq.puts, key=lambda put: put["key"]) == [
        {"key": uid, "partition_id": "train", "tag": {"status": status}}
        for uid, terminal in (("uid-0", "failure"), ("uid-1", "finished"))
        for status in ("running", terminal)
    ]
    assert len(runtime.aborted_sessions) == 1
    assert runtime.aborted_sessions[0].startswith("session-sample-0-rollout-0-")
    assert all(session_id.startswith("session-sample-1-rollout-0-") for session_id in runtime.finalized_sessions)


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_generate_sequences_publishes_session_status_markers(fake_tq, session_tq_schema):
    """Each session gets a running marker, then finished after its trajectories land in TQ or failure on error;
    the prompt status stays terminal-last."""
    runtime = _FakeGatewayManager(
        {
            "session-sample-0-rollout-0": [_trajectory()],
            "session-sample-0-rollout-1": [_trajectory()],
        }
    )

    async def agent_runner(*, session, **kwargs):
        if session.session_id.startswith("session-sample-0-rollout-1-"):
            raise RuntimeError("gateway failed once")
        return TaskResult()

    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(agent_runner)},
        gateway_manager=runtime,
        n=2,
        val_n=2,
    )

    await framework.generate_sequences(_build_prompts(count=1, global_steps=8))

    assert sorted(_session_puts(fake_tq), key=lambda put: (put["key"], put["tag"]["status"] != "running")) == [
        {
            "key": f"uid-0_{session_id}",
            "partition_id": "train",
            "tag": {"is_session": True, "status": status, "session_id": session_id},
        }
        for session_id, terminal in ((0, "finished"), (1, "failure"))
        for status in ("running", terminal)
    ]
    events = fake_tq.events
    assert events[0] == ("put", "uid-0", "running")
    assert events[-1] == ("put", "uid-0", "finished")
    assert events.index(("batch_put", ("uid-0_0_0",))) < events.index(("put", "uid-0_0", "finished"))
    assert events.index(("put", "uid-0_1", "running")) < events.index(("put", "uid-0_1", "failure"))


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_generate_sequences_finishes_session_before_siblings_settle(fake_tq, session_tq_schema):
    """A finished session releases its slot immediately instead of waiting for the rest of its prompt group."""
    runtime = _FakeGatewayManager(
        {
            "session-sample-0-rollout-0": [_trajectory()],
            "session-sample-0-rollout-1": [_trajectory()],
        }
    )
    sibling_finished_while_running = asyncio.Event()

    async def agent_runner(*, session, **kwargs):
        if session.session_id.startswith("session-sample-0-rollout-1-"):
            for _ in range(500):
                if ("put", "uid-0_0", "finished") in fake_tq.events:
                    sibling_finished_while_running.set()
                    break
                await asyncio.sleep(0.01)
        return TaskResult()

    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(agent_runner)},
        gateway_manager=runtime,
        n=2,
        val_n=2,
    )

    await framework.generate_sequences(_build_prompts(count=1, global_steps=8))

    assert sibling_finished_while_running.is_set()
    assert ("put", "uid-0", "finished") not in fake_tq.events[: fake_tq.events.index(("put", "uid-0_1", "finished"))]
    assert fake_tq.events[-1] == ("put", "uid-0", "finished")


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_generate_sequences_marks_empty_session_failed(fake_tq, session_tq_schema):
    """A session filtered to no trajectories publishes a failure marker and writes no trajectory."""
    runtime = _FakeGatewayManager({"session-sample-0-rollout-0": [_trajectory()]})

    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
        gateway_manager=runtime,
        trajectory_postprocessor_fqn=f"{__name__}._empty_trajectory_postprocessor",
        n=1,
        val_n=1,
    )

    with pytest.raises(RuntimeError, match="All rollouts failed at global_steps=9"):
        await framework.generate_sequences(_build_prompts(count=1, global_steps=9, validate=True))

    assert fake_tq.batch_puts == []
    assert [(put["key"], put["partition_id"], put["tag"]["status"]) for put in _session_puts(fake_tq)] == [
        ("uid-0_0", "val", "running"),
        ("uid-0_0", "val", "failure"),
    ]
    assert fake_tq.events[-1] == ("put", "uid-0", "failure")


# ---------------------------------------------------------------------------
# _score_trajectories method-level tests
# ---------------------------------------------------------------------------


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_score_trajectories_dispatches_only_final_trajectory():
    """Reward scoring dispatches only the final trajectory to the worker and
    broadcasts that score and extra info to every trajectory in the session.

    Explicit reward context is merged into the worker input without becoming
    validation output on its own.
    """

    class _ComputeScoreRemote:
        def __init__(self):
            self.calls = []

        async def remote(self, data):
            self.calls.append(data)
            return {"reward_score": 0.42, "reward_extra_info": {"acc": 1.0, "format": 0.8}}

    class _StubWorker:
        def __init__(self):
            self.compute_score = _ComputeScoreRemote()

    worker = _StubWorker()

    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
        gateway_manager=_FakeGatewayManager({}),
        reward_loop_worker_handles=[worker],
        n=1,
        val_n=1,
    )

    trajectories = [
        Trajectory(prompt_ids=[1, 2], response_ids=[3, 4], response_mask=[1, 1], num_turns=1),
        Trajectory(prompt_ids=[5, 6], response_ids=[7, 8], response_mask=[1, 1], num_turns=2),
        Trajectory(
            prompt_ids=[9, 10],
            response_ids=[11, 12],
            response_mask=[1, 1],
            num_turns=3,
        ),
    ]
    sample_fields = {
        "data_source": "test",
        "raw_prompt": [{"role": "user", "content": "hi"}],
        "extra_info": {"index": "from-sample", "case_id": "case-1"},
        "tools_kwargs": {"tool": "search"},
        "agent_name": "deepeyes",
    }
    annotations = await framework._score_trajectories(
        trajectories,
        sample_fields,
        TaskResult(
            reward=0.9,
            accuracy=1.0,
            extra_info={"index": "from-reward-context"},
        ),
    )

    assert len(worker.compute_score.calls) == 1
    data = worker.compute_score.calls[0]
    assert data.batch["prompts"].tolist() == [[9, 10]]
    assert data.batch["responses"].tolist() == [[11, 12]]
    assert data.batch["input_ids"].tolist() == [[9, 10, 11, 12]]
    assert data.batch["attention_mask"].tolist() == [[1, 1, 1, 1]]
    assert data.non_tensor_batch["data_source"].tolist() == ["test"]
    assert data.non_tensor_batch["raw_prompt"].tolist() == [[{"role": "user", "content": "hi"}]]
    assert data.non_tensor_batch["reward_model"].tolist() == [{"ground_truth": None}]
    assert data.non_tensor_batch["extra_info"].tolist() == [
        {
            "index": "from-sample",
            "case_id": "case-1",
            "runner_reward_info": {
                "reward": 0.9,
                "reward_valid": True,
                "metrics": {"acc": 1.0},
                "reward_context": {"index": "from-reward-context"},
            },
        }
    ]
    assert data.non_tensor_batch["tools_kwargs"].tolist() == [{"tool": "search"}]
    assert data.non_tensor_batch["agent_name"].tolist() == ["deepeyes"]
    assert data.non_tensor_batch["__num_turns__"].tolist() == [3]
    assert annotations == [
        (0.42, {"acc": 1.0, "format": 0.8}),
        (0.42, {"acc": 1.0, "format": 0.8}),
        (0.42, {"acc": 1.0, "format": 0.8}),
    ]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("termination", ["timeout", "parent_cancel"])
async def test_ray_task_termination_cancels_runner_and_aborts_session(monkeypatch, fake_tq, termination):
    """Timeout and parent cancellation clean up both sides of a ray_task session.

    ``asyncio.wait_for`` only bounds the parent's await; without an explicit
    ``ray.cancel`` the remote runner (and its sandbox) would keep running and
    consuming a worker slot. Mirrors real Ray semantics: after a graceful
    ``ray.cancel``, awaiting the ObjectRef raises (TaskCancelledError), so the
    framework must not escalate to a force-kill.
    """
    from uni_agent.framework import framework as framework_module

    remote_started = asyncio.Event()
    cancel_calls: list[dict] = []

    class _TaskCancelledError(Exception):
        pass

    class _PendingRef:
        def __init__(self):
            self.cancelled = False

        def __await__(self):
            remote_started.set()
            fut: asyncio.Future = asyncio.get_running_loop().create_future()
            if self.cancelled:
                fut.set_exception(_TaskCancelledError("runner task cancelled"))
            return fut.__await__()

    def fake_remote(*args, **kwargs):
        return _PendingRef()

    def fake_cancel(ref, *, force=False):
        cancel_calls.append({"ref": ref, "force": force})
        ref.cancelled = True

    monkeypatch.setattr(framework_module._run_agent_runner_ray_task, "remote", fake_remote)
    monkeypatch.setattr(framework_module, "ray", types.SimpleNamespace(cancel=fake_cancel))

    class _GatewayManager(_FakeGatewayManager):
        async def abort_session(self, session_id: str) -> None:
            await super().abort_session(session_id)
            if termination == "parent_cancel":
                raise RuntimeError("gateway unavailable")

    runtime = _GatewayManager({})
    framework = await _build_framework_with_agent_runners(
        agent_runners={
            "runner": {
                "runner_fqn": "tests.uni_agent.support.logging_runner",
                "dispatch_mode": "ray_task",
                "session_timeout_seconds": 0.01 if termination == "timeout" else 10.0,
            }
        },
        gateway_manager=runtime,
    )
    framework._RUNNER_CANCEL_GRACE_SECONDS = 1.0

    task = asyncio.create_task(framework.generate_sequences(_build_prompts(count=1, global_steps=3)))
    await remote_started.wait()
    if termination == "parent_cancel":
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        with pytest.raises(RuntimeError, match="All rollouts failed"):
            await task

    # One graceful cancel only: the post-cancel await raised TaskCancelledError,
    # so no force-kill escalation happened.
    assert [call["force"] for call in cancel_calls] == [False]
    assert runtime.aborted_sessions, "terminated session must be aborted"


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("validate,mask_unfinished", [(False, True), (True, False)])
async def test_runner_reward_context_survives_tq_without_changing_training_fields(fake_tq, validate, mask_unfinished):
    context = {
        "eval_completed": False,
        "eval_exit_code": 1,
        "eval_execution_time": 2.5,
        "eval_report": {
            "found_eval_status": True,
            "status_map": {"test_fix": "FAILED", "test_existing": "PASSED"},
            "resolved": False,
        },
        "agent_error": "RuntimeError: agent upload failed",
    }

    async def scored_runner(**kwargs):
        return TaskResult(reward=0.75, accuracy=0.5, finished=False, extra_info=context)

    gateway_extra = {"runner_reward_info": {"reward_context": {"eval_completed": True}}, "gateway_field": 17}
    trajectories = [
        _trajectory(response_ids=[30, 31, 32], response_mask=[1, 0, 1], extra_fields=gateway_extra),
        _trajectory(response_ids=[40, 41], response_mask=[1, 1], extra_fields=gateway_extra),
    ]
    runtime = _FakeGatewayManager({"session-sample-0-rollout-0": trajectories})
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(scored_runner)},
        gateway_manager=runtime,
        mask_unfinished_episode=mask_unfinished,
    )

    await framework.generate_sequences(_build_prompts(count=1, global_steps=7, validate=validate))

    assert len(fake_tq.batch_puts) == 1
    batch = fake_tq.batch_puts[0]
    assert batch["partition_id"] == ("val" if validate else "train")
    assert batch["keys"] == ["uid-0_0_0", "uid-0_0_1"]
    assert [tag["uid"] for tag in batch["tags"]] == ["uid-0", "uid-0"]
    assert tu.get(batch["fields"], "session_id") == [0, 0]
    for index, trajectory in enumerate(trajectories):
        fields = batch["fields"]
        assert fields["rm_scores"][index].tolist() == [0.0] * (len(trajectory.response_ids) - 1) + [0.75]
        expected_mask = [0] * len(trajectory.response_ids) if mask_unfinished else trajectory.response_mask
        assert fields["response_mask"][index].tolist() == expected_mask
        assert fields["loss_mask"][index].tolist() == expected_mask
    for extra in tu.get(batch["fields"], "extra_fields"):
        assert extra["runner_reward_info"] == {
            "reward": 0.75,
            "reward_valid": True,
            "metrics": {"acc": 0.5},
            "reward_context": context,
        }
        assert extra["reward_extra_info"] == {"acc": 0.5}
        assert extra["gateway_field"] == 17
    assert gateway_extra["runner_reward_info"] == {"reward_context": {"eval_completed": True}}
    assert fake_tq.puts == [
        {
            "key": "uid-0",
            "partition_id": "val" if validate else "train",
            "tag": {"status": "running"},
        },
        {
            "key": "uid-0",
            "partition_id": "val" if validate else "train",
            "tag": {"status": "finished"},
        },
    ]
    assert "runner_reward_info" not in framework._trajectory_meta(trajectories[0])


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_session_hooks_default_to_gateway_manager_lifecycle(fake_tq):
    """The default hooks open and close exactly the session they are given."""
    runtime = _FakeGatewayManager({"session-sample-0-rollout-0": [_trajectory()]})
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
        gateway_manager=runtime,
    )

    await framework.generate_sequences(_build_prompts(count=1))

    assert len(runtime.created_sessions) == 1
    assert runtime.created_sessions == runtime.finalized_sessions
    assert runtime.aborted_sessions == []


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_session_hooks_pass_sampling_params_as_per_rollout_copies(fake_tq, monkeypatch):
    """Each rollout's session receives its own copy of the sampling params."""
    params = {"temperature": 0.1, "top_p": 0.9}
    monkeypatch.setattr(
        GatewayAgentFramework,
        "_build_session_sampling_params",
        lambda self, **_: params,
    )
    runtime = _FakeGatewayManager(
        {
            "session-sample-0-rollout-0": [_trajectory()],
            "session-sample-0-rollout-1": [_trajectory()],
        }
    )
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
        gateway_manager=runtime,
        n=2,
    )

    await framework.generate_sequences(_build_prompts(count=1))

    sampling_params = [kwargs["sampling_params"] for kwargs in runtime.created_session_kwargs]
    assert sampling_params == [params, params]
    assert sampling_params[0] is not params
    assert sampling_params[0] is not sampling_params[1]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_runner_failure_aborts_session_without_finalizing(fake_tq):
    """A failing runner aborts its session and never closes it."""

    async def _failing_runner(**_):
        raise RuntimeError("boom")

    runtime = _FakeGatewayManager({})
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_failing_runner)},
        gateway_manager=runtime,
    )

    with pytest.raises(RuntimeError, match="All rollouts failed"):
        await framework.generate_sequences(_build_prompts(count=1))

    assert runtime.created_sessions == runtime.aborted_sessions
    assert runtime.finalized_sessions == []


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_ray_task_runner_is_not_rerun_after_its_worker_dies(tmp_path, fake_tq, session_tq_schema):
    """A runner whose Ray worker dies fails its session; Ray must not re-run it in the same session.

    A re-run would start a second attempt against a Gateway session that still holds the dead attempt's
    chain, so the session would finalize with both attempts' trajectories, all scored with the re-run's result.
    """
    attempts_path = tmp_path / "attempts"
    runtime = _FakeGatewayManager({"session-sample-0-rollout-0": [_trajectory()]})
    framework = await _build_framework_with_agent_runners(
        agent_runners={
            "runner": {
                "runner_fqn": "tests.uni_agent.support.worker_killing_runner",
                "runner_kwargs": {"attempts_path": str(attempts_path)},
                "dispatch_mode": "ray_task",
            }
        },
        gateway_manager=runtime,
    )

    with pytest.raises(RuntimeError, match="All rollouts failed"):
        await framework.generate_sequences(_build_prompts(count=1))

    assert attempts_path.read_text().splitlines() == ["attempt"]
    assert runtime.created_sessions == runtime.aborted_sessions
    assert runtime.finalized_sessions == []
    assert fake_tq.batch_puts == []
    assert [put["tag"]["status"] for put in _session_puts(fake_tq)] == ["running", "failure"]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("validate", [False, True])
async def test_per_prompt_rollout_n_generates_only_requested_prefix(fake_tq, session_tq_schema, validate):
    counts = [1, 3]
    runtime = _FakeGatewayManager(
        {f"session-sample-{i}-rollout-{j}": [_trajectory()] for i, count in enumerate(counts) for j in range(count)}
    )
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
        gateway_manager=runtime,
        n=8,
        val_n=4,
    )
    prompts = _build_prompts(validate=validate)
    tu.assign_non_tensor_stack(prompts, "__rollout_n__", counts)
    await framework.generate_sequences(prompts)

    assert len(runtime.created_sessions) == sum(counts)
    assert {key for put in fake_tq.batch_puts for key in put["keys"]} == {
        f"uid-{i}_{j}_0" for i, count in enumerate(counts) for j in range(count)
    }
    assert {put["key"] for put in _session_puts(fake_tq)} == {
        f"uid-{i}_{j}" for i, count in enumerate(counts) for j in range(count)
    }
    assert all("__rollout_n__" not in put["fields"] for put in fake_tq.batch_puts)
    assert list(tu.get(prompts, "__rollout_n__")) == counts
    assert framework._rollout_config.n == 8
    assert framework._rollout_config.val_kwargs.n == 4


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_prompt_failure_counts_requested_sessions(fake_tq, monkeypatch):
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
        gateway_manager=_FakeGatewayManager({}),
        n=8,
    )

    async def fail_prompt(**kwargs):
        assert "__rollout_n__" not in kwargs["sample_fields"]
        raise RuntimeError("prompt setup failed")

    monkeypatch.setattr(framework, "_run_prompt_rollouts", fail_prompt)
    prompts = _build_prompts()
    tu.assign_non_tensor_stack(prompts, "__rollout_n__", [1, 3])
    stats = await framework._run_batch_rollouts(prompts, global_steps=7, partition_id="train", num_sessions=8)
    assert stats["num_failed_sessions"] == 4
    assert stats["num_failed_uids"] == 2


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("validate", [False, True])
@pytest.mark.parametrize(
    "payload",
    [
        {"exception_info": {"exception_type": "VerifierExecutionError"}},
        {"verifier_result": {"rewards": {"reward": 1e40}}},
        {"verifier_result": {"rewards": {"reward": -1e40}}},
    ],
)
async def test_harbor_invalid_trial_is_not_a_training_zero(tmp_path, fake_tq, validate, payload):
    from uni_agent.tasks.harbor.reward import task_result_from_harbor_trial

    async def runner(**kwargs):
        return task_result_from_harbor_trial(
            payload,
            trial_dir=tmp_path,
            cli_exit_code=0,
            stdout="",
            stderr="",
            elapsed=0.1,
        )

    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(runner)},
        gateway_manager=_FakeGatewayManager({"session-sample-0-rollout-0": [_trajectory()]}),
        log_dir=str(tmp_path),
        n=1,
        val_n=1,
    )
    prompts = _build_prompts(count=1, global_steps=7, validate=validate)
    if validate:
        await framework.generate_sequences(prompts)
        assert len(fake_tq.batch_puts) == 1
        assert fake_tq.batch_puts[0]["fields"]["rm_scores"][0].sum().item() == 0.0
    else:
        with pytest.raises(RuntimeError, match="All rollouts failed"):
            await framework.generate_sequences(prompts)
        assert fake_tq.batch_puts == []
        assert fake_tq.puts[-1]["tag"]["status"] == "failure"
        assert list(tmp_path.rglob("dropped_trajectory.json"))


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("score", [0, 1])
async def test_harbor_keeps_valid_sibling(tmp_path, fake_tq, score):
    from uni_agent.tasks.harbor.reward import task_result_from_harbor_trial

    async def runner(*, session, **kwargs):
        payload = {"verifier_result": {"rewards": {"reward": score}}}
        if session.session_id.startswith("session-sample-0-rollout-1-"):
            payload = {}
        return task_result_from_harbor_trial(
            payload,
            trial_dir=tmp_path,
            cli_exit_code=0,
            stdout="",
            stderr="",
            elapsed=0.1,
        )

    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(runner)},
        gateway_manager=_FakeGatewayManager({f"session-sample-0-rollout-{i}": [_trajectory()] for i in range(2)}),
        n=2,
    )
    await framework.generate_sequences(_build_prompts(count=1, global_steps=7, validate=False))
    assert [put["keys"] for put in fake_tq.batch_puts] == [["uid-0_0_0"]]
    assert fake_tq.batch_puts[0]["fields"]["rm_scores"][0].sum().item() == score
    assert fake_tq.puts[-1]["tag"]["status"] == "finished"


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize(
    ("exception", "score", "exit_code", "allow", "eligible"),
    [
        ("AgentTimeoutError", 1, 0, False, False),
        ("AgentTimeoutError", 1, 0, True, True),
        ("AgentTimeoutError", 0, 0, True, True),
        ("AgentTimeoutError", None, 0, True, False),
        ("AgentTimeoutError", 1, 1, True, False),
        ("VerifierExecutionError", 1, 0, True, False),
        (None, float("nan"), 0, False, False),
        (None, float("inf"), 0, False, False),
        (None, float.fromhex("0x1.fffffep+127"), 0, False, True),
        (None, 10**400, 0, False, False),
        (None, None, 0, False, False),
    ],
)
def test_harbor_reward_validity(tmp_path, exception, score, exit_code, allow, eligible):
    from uni_agent.tasks.harbor.reward import task_result_from_harbor_trial

    payload = {"verifier_result": {"rewards": {"reward": score}}}
    if exception:
        payload["exception_info"] = {"exception_type": exception}
    result = task_result_from_harbor_trial(
        payload,
        trial_dir=tmp_path,
        cli_exit_code=exit_code,
        stdout="",
        stderr="",
        elapsed=1,
        accept_scored_timeouts=allow,
    )
    assert result.finished is (False if exception == "AgentTimeoutError" else None)
    assert result.reward_valid is eligible
    assert result.reward == (score if eligible else 0.0)
    if exception:
        assert result.extra_info["eval_report"]["exception"]["exception_type"] == exception


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("validate", [False, True])
@pytest.mark.parametrize("source", ["custom", "colocated", "fallback"])
async def test_invalid_runner_reward_preserves_external_scoring(tmp_path, fake_tq, validate, source):
    from uni_agent.tasks.harbor.reward import task_result_from_harbor_trial

    seen = []

    class Score:
        async def remote(self, data):
            seen.append(data.non_tensor_batch["extra_info"][0]["runner_reward_info"])
            return {"reward_score": 0.75}

    class Worker:
        compute_score = Score()

    async def runner(**kwargs):
        if source == "fallback":
            return TaskResult(reward=None, reward_valid=False)
        return task_result_from_harbor_trial({}, trial_dir=tmp_path, cli_exit_code=0, stdout="", stderr="", elapsed=0.1)

    colocated = source == "colocated"
    config = (
        {"reward_model": {"enable": True, "enable_resource_pool": False}}
        if colocated
        else {"custom_reward_function": {"path": "pkg://custom_reward.py"}}
    )
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(runner)},
        gateway_manager=_FakeGatewayManager({"session-sample-0-rollout-0": [_trajectory()]}),
        reward_loop_worker_handles=None if colocated else [Worker()],
        reward_config={} if source == "fallback" else config,
        n=1,
        val_n=1,
    )
    await framework.generate_sequences(_build_prompts(count=1, global_steps=7, validate=validate))
    assert len(fake_tq.batch_puts) == 1
    if not colocated:
        assert seen[0]["reward_valid"] is False
    # Colocated scoring replaces the placeholder later in the trainer.
    assert fake_tq.batch_puts[0]["fields"]["rm_scores"][0].sum().item() == (0.0 if colocated else 0.75)


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path,name",
    [
        ("pkg://uni_agent.framework.task_runner", "score_from_runner_result"),
        ("pkg://uni_agent.framework.task_runner", "compute_score"),
        ("pkg://uni_agent/framework/task_runner", "compute_score"),
        ("file://uni_agent/framework/task_runner.py", "compute_score"),
        (None, "compute_score"),
    ],
)
@pytest.mark.parametrize("validate,valid", [(False, False), (True, False), (False, True)])
async def test_runner_reward_adapter_respects_validity(fake_tq, path, name, validate, valid):
    from uni_agent.framework import task_runner

    class Score:
        async def remote(self, data):
            result = getattr(task_runner, name)(
                data_source="harbor",
                solution_str="",
                ground_truth=None,
                extra_info=data.non_tensor_batch["extra_info"][0],
            )
            return {"reward_score": result["score"]}

    async def runner(**kwargs):
        return TaskResult(reward=0.0, reward_valid=valid)

    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(runner)},
        gateway_manager=_FakeGatewayManager({"session-sample-0-rollout-0": [_trajectory()]}),
        reward_loop_worker_handles=[types.SimpleNamespace(compute_score=Score())],
        reward_config={"custom_reward_function": {"path": path, "name": name}},
    )
    prompts = _build_prompts(count=1, global_steps=7, validate=validate)
    if path is None:
        framework = GatewayAgentFramework(
            framework.gateway_manager,
            runner_registry=framework.runner_registry,
            rollout_config=framework._rollout_config,
            reward_loop_worker_handles=framework.reward_loop_worker_handles,
            custom_reward_function_configured=True,
            worker_forwards_runner_reward=True,
        )
    if valid or validate:
        await framework.generate_sequences(prompts)
        assert fake_tq.batch_puts[0]["fields"]["rm_scores"][0].sum().item() == 0.0
    else:
        with pytest.raises(RuntimeError, match="All rollouts failed"):
            await framework.generate_sequences(prompts)
        assert fake_tq.batch_puts == []


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("mask", [False, True])
async def test_scored_timeout_respects_unfinished_mask(tmp_path, fake_tq, mask):
    from uni_agent.tasks.harbor.reward import task_result_from_harbor_trial

    async def runner(**kwargs):
        return task_result_from_harbor_trial(
            {"exception_info": {"exception_type": "AgentTimeoutError"}, "verifier_result": {"rewards": {"reward": 1}}},
            trial_dir=tmp_path,
            cli_exit_code=0,
            stdout="",
            stderr="",
            elapsed=1,
            accept_scored_timeouts=True,
        )

    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(runner)},
        gateway_manager=_FakeGatewayManager(
            {"session-sample-0-rollout-0": [_trajectory(response_ids=[20, 21], response_mask=[1, 1])]}
        ),
        mask_unfinished_episode=mask,
    )
    await framework.generate_sequences(_build_prompts(count=1, global_steps=7, validate=False))
    fields = fake_tq.batch_puts[0]["fields"]
    assert fields["rm_scores"][0].sum().item() == 1.0
    assert fields["loss_mask"][0].tolist() == ([0, 0] if mask else [1, 1])


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize("score", [1e40, -1e40])
def test_harbor_preserves_large_finite_score_for_reporting(tmp_path, score):
    from uni_agent.tasks.harbor.reward import task_result_from_harbor_trial

    result = task_result_from_harbor_trial(
        {"verifier_result": {"rewards": {"reward": score}}},
        trial_dir=tmp_path,
        cli_exit_code=0,
        stdout="",
        stderr="",
        elapsed=0.1,
    )
    assert result.extra_info["eval_completed"] is True
    assert result.extra_info["eval_report"]["error"] is None
    assert result.reward == result.accuracy == score


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("override", [False, True])
async def test_runner_reward_adapter_uses_configured_extra_info(fake_tq, override):
    from omegaconf import OmegaConf

    from verl.trainer.ppo.reward import get_custom_reward_fn

    config = {
        "custom_reward_function": {
            "path": "pkg://uni_agent.framework.task_runner",
            "name": "score_from_runner_result",
            "reward_kwargs": {"extra_info": {"runner_reward_info": {"reward": 0.75, "metrics": {}}}},
        }
    }
    if not override:
        config["custom_reward_function"]["reward_kwargs"] = {"data_source": "other"}
    score = get_custom_reward_fn(OmegaConf.create({"reward": config}))

    class Score:
        async def remote(self, data):
            result = score(
                data_source="harbor",
                solution_str="",
                ground_truth=None,
                extra_info=data.non_tensor_batch["extra_info"][0],
            )
            return {"reward_score": result["score"]}

    async def runner(**kwargs):
        return TaskResult(reward=0.0, reward_valid=False)

    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(runner)},
        gateway_manager=_FakeGatewayManager({"session-sample-0-rollout-0": [_trajectory()]}),
        reward_loop_worker_handles=[types.SimpleNamespace(compute_score=Score())],
        reward_config=config,
    )
    prompts = _build_prompts(count=1, global_steps=7, validate=False)
    if override:
        await framework.generate_sequences(prompts)
        assert fake_tq.batch_puts[0]["fields"]["rm_scores"][0].sum().item() == 0.75
    else:
        with pytest.raises(RuntimeError, match="All rollouts failed"):
            await framework.generate_sequences(prompts)
        assert fake_tq.batch_puts == []
