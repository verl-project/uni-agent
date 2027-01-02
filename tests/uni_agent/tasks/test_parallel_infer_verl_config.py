from __future__ import annotations

import json
import os
import sys
from argparse import ArgumentParser, ArgumentTypeError, Namespace
from types import SimpleNamespace
from unittest.mock import Mock

import hydra
import pytest
from omegaconf import OmegaConf, open_dict

pytest.importorskip("ray")

from examples.framework_v2 import parallel_infer_verl as parallel_infer_verl_v2
from examples.inference import parallel_infer_verl
from examples.inference.parallel_infer_verl import _parse_json_object, init_config


def _parse_inference_args(monkeypatch, *argv):
    parse_args = ArgumentParser.parse_args
    captured = None

    class ParsedArgs(Exception):
        pass

    def capture(parser):
        nonlocal captured
        captured = parse_args(parser, ["--task-config", "/unused.yaml", *argv])

        def parsed():
            raise ParsedArgs

        monkeypatch.setattr(parallel_infer_verl.ray, "init", parsed)
        return captured

    monkeypatch.setattr(ArgumentParser, "parse_args", capture)
    with pytest.raises(ParsedArgs):
        parallel_infer_verl.main()
    return captured


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize("override", [False, True])
def test_prompt_length_cli_can_override_invalid_environment(monkeypatch, capsys, override):
    monkeypatch.setenv("PROMPT_LENGTH", "invalid")
    if override:
        args = _parse_inference_args(monkeypatch, "--prompt-length", "2048")
        assert args.prompt_length == 2048
    else:
        with pytest.raises(SystemExit) as exc:
            _parse_inference_args(monkeypatch)
        assert exc.value.code == 2
        assert "--prompt-length: invalid int value" in capsys.readouterr().err


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize("value", [0, -1, -65537])
def test_prompt_length_rejects_non_positive_values(monkeypatch, capsys, value):
    with pytest.raises(SystemExit) as exc:
        _parse_inference_args(monkeypatch, "--prompt-length", str(value))
    assert exc.value.code == 2
    assert "must be >= 1" in capsys.readouterr().err


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize("value", [0, -1])
def test_prompt_length_rejects_non_positive_environment_values(monkeypatch, capsys, value):
    monkeypatch.setenv("PROMPT_LENGTH", str(value))
    with pytest.raises(SystemExit) as exc:
        _parse_inference_args(monkeypatch)
    assert exc.value.code == 2
    assert "must be >= 1" in capsys.readouterr().err


@pytest.mark.cpu
@pytest.mark.level0
def test_shared_inference_preserves_defaults_and_accepts_recipe_overrides(monkeypatch):
    monkeypatch.setenv("LIMIT", "7")
    with monkeypatch.context() as context:
        args = _parse_inference_args(context)
    assert args.limit is None
    assert args.concurrency == int(os.getenv("GLOBAL_CONCURRENCY", 128))
    assert (args.n_gpus_per_node, args.tensor_parallel_size, args.gateway_count) == (8, 4, 4)

    args = _parse_inference_args(
        monkeypatch,
        "--limit",
        "1",
        "--concurrency",
        "1",
        "--n-gpus-per-node",
        "1",
        "--tensor-parallel-size",
        "1",
        "--gateway-count",
        "1",
    )
    assert (args.limit, args.concurrency, args.n_gpus_per_node, args.tensor_parallel_size, args.gateway_count) == (
        1,
        1,
        1,
        1,
        1,
    )


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize("value", ["{", "[]", "null", "true", '"text"', "3"])
def test_native_engine_options_require_a_json_object(monkeypatch, capsys, value):
    with pytest.raises(SystemExit) as exc:
        _parse_inference_args(monkeypatch, "--engine-kwargs", value)
    assert exc.value.code == 2
    assert "--engine-kwargs must be a JSON object" in capsys.readouterr().err


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize(
    "engine,device,options",
    [
        (
            "vllm",
            "cuda",
            {"compilation_config": {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1]}},
        ),
        (
            "vllm",
            "npu",
            {
                "compilation_config": {
                    "mode": 3,
                    "cudagraph_mode": "FULL_DECODE_ONLY",
                    "cudagraph_capture_sizes": [1],
                    "pass_config": {"enable_sp": False},
                }
            },
        ),
        (
            "sglang",
            "cuda",
            {
                "cuda_graph_config": {
                    "decode": {"backend": "full", "bs": [1], "max_bs": 1},
                    "prefill": {"backend": "disabled"},
                },
                "enable_torch_compile": False,
            },
        ),
        (
            "sglang",
            "npu",
            {
                "cuda_graph_config": {
                    "decode": {"backend": "full", "bs": [1], "max_bs": 1},
                    "prefill": {"backend": "disabled"},
                },
                "enable_torch_compile": False,
            },
        ),
    ],
)
def test_native_engine_options_merge_without_losing_backend_defaults(monkeypatch, engine, device, options):
    from verl.plugin import platform

    monkeypatch.setattr(platform, "get_platform", lambda: SimpleNamespace(device_name=device))
    with monkeypatch.context() as context:
        args = _parse_inference_args(context, "--engine", engine)
    baseline = init_config(args, served_model_name="policy")
    args.engine_kwargs = options
    config = init_config(args, served_model_name="policy")
    actual = OmegaConf.to_container(config.actor_rollout_ref.rollout.engine_kwargs, resolve=True)
    expected = OmegaConf.to_container(baseline.actor_rollout_ref.rollout.engine_kwargs, resolve=True)
    expected[engine].update(options)
    assert actual == expected
    assert config.actor_rollout_ref.rollout.enforce_eager is False
    with monkeypatch.context() as context:
        parsed = _parse_inference_args(context, "--engine", engine, "--engine-kwargs", json.dumps(options))
    assert parsed.engine_kwargs == options


@pytest.mark.cpu
@pytest.mark.level0
def test_empty_native_options_preserve_the_default_configuration(monkeypatch):
    args = _parse_inference_args(monkeypatch)
    baseline = init_config(args, served_model_name="policy")
    args.engine_kwargs = {}
    actual = init_config(args, served_model_name="policy")
    assert OmegaConf.to_container(actual, resolve=True) == OmegaConf.to_container(baseline, resolve=True)


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize("configured", [None, False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_language_model_only_is_opt_in_and_preserves_config(monkeypatch, configured, enabled):
    args = _parse_inference_args(monkeypatch, *(["--language-model-only"] if enabled else []))
    compose = hydra.compose

    def compose_with_engine_setting(*args, **kwargs):
        config = compose(*args, **kwargs)
        engine = config.actor_rollout_ref.rollout.engine_kwargs.vllm
        with open_dict(engine):
            if configured is None:
                engine.pop("language_model_only", None)
            else:
                engine.language_model_only = configured
        return config

    monkeypatch.setattr(hydra, "compose", compose_with_engine_setting)
    config = init_config(args, served_model_name="policy")
    engine = config.actor_rollout_ref.rollout.engine_kwargs.vllm
    if enabled:
        assert engine.language_model_only is True
    elif configured is None:
        assert "language_model_only" not in engine
    else:
        assert OmegaConf.select(engine, "language_model_only") is configured


@pytest.fixture
def infer_args():
    return Namespace(
        temperature=0.4,
        top_p=0.85,
        top_k=20,
        apply_chat_template_kwargs={
            "enable_thinking": True,
            "reasoning_effort": "max",
            "drop_thinking": False,
        },
        allowed_request_sampling_param_keys=["temperature", "top_p", "top_k"],
        n=2,
        nnodes=1,
        n_gpus_per_node=1,
        model_path="/tmp/test-model",
        engine="vllm",
        tensor_parallel_size=1,
        gpu_memory_utilization=0.8,
        enable_rollout_routing_replay=False,
        tool_parser="qwen3_coder",
        gateway_count=1,
        concurrency=4,
        task_config="/not-loaded-until-task-preparation.yaml",
        log_dir="/tmp/test-inference",
        language_model_only=False,
        prompt_length=2048,
        response_length=8192,
    )


@pytest.mark.cpu
@pytest.mark.level0
def test_inference_sampling_uses_run_options_and_preserves_length_configuration(infer_args):
    config = init_config(infer_args, served_model_name="policy")

    rollout = config.actor_rollout_ref.rollout
    for sampling in (rollout, rollout.val_kwargs):
        assert sampling.temperature == 0.4
        assert sampling.top_p == 0.85
        assert sampling.top_k == 20
    assert rollout.val_kwargs.do_sample is True
    expected_prompt_length = infer_args.prompt_length
    expected_response_length = infer_args.response_length
    assert rollout.prompt_length == config.data.max_prompt_length == expected_prompt_length
    assert rollout.response_length == config.data.max_response_length == expected_response_length
    assert rollout.max_model_len == expected_prompt_length + expected_response_length
    assert dict(config.data.apply_chat_template_kwargs) == {
        "enable_thinking": True,
        "reasoning_effort": "max",
        "drop_thinking": False,
    }
    assert rollout.custom.agent_framework.allowed_request_sampling_param_keys == ["temperature", "top_p", "top_k"]
    task_runner = rollout.custom.agent_framework.agent_runners.task
    assert task_runner.runner_kwargs.task_config_path == infer_args.task_config


def test_parse_apply_chat_template_kwargs_requires_json_object():
    assert _parse_json_object('{"enable_thinking":true,"thinking_budget":4096}') == {
        "enable_thinking": True,
        "thinking_budget": 4096,
    }
    with pytest.raises(ArgumentTypeError, match="expected a JSON object"):
        _parse_json_object('["not", "an", "object"]')
    with pytest.raises(ArgumentTypeError, match="invalid JSON object"):
        _parse_json_object("{")


@pytest.mark.cpu
@pytest.mark.level0
def test_inference_language_model_only_wires_vllm_and_rejects_other_engines():
    args = Namespace(
        temperature=0.4,
        top_p=0.85,
        top_k=20,
        allowed_request_sampling_param_keys=["temperature", "top_p", "top_k"],
        n=1,
        nnodes=1,
        n_gpus_per_node=1,
        model_path="/tmp/test-model",
        engine="vllm",
        tensor_parallel_size=1,
        gpu_memory_utilization=0.8,
        enable_rollout_routing_replay=False,
        language_model_only=True,
        tool_parser="qwen3_coder",
        gateway_count=1,
        concurrency=1,
        task_config="/not-loaded-until-task-preparation.yaml",
        log_dir="/tmp/test-inference",
        prompt_length=2048,
        response_length=8192,
    )

    config = init_config(args, served_model_name="policy")
    assert config.actor_rollout_ref.rollout.engine_kwargs.vllm.language_model_only is True

    args.engine = "unsupported"
    with pytest.raises(ValueError, match="only with --engine vllm or sglang"):
        init_config(args, served_model_name="policy")


@pytest.mark.cpu
@pytest.mark.level0
def test_shared_inference_cli_preserves_existing_defaults(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["parallel_infer_verl.py", "--task-config", "unused.yaml"])
    monkeypatch.delenv("LIMIT", raising=False)
    parse_args = parallel_infer_verl.argparse.ArgumentParser.parse_args

    class ParsedDefaults(Exception):
        pass

    def check_defaults(parser):
        args = parse_args(parser)
        assert args.limit is None
        assert args.concurrency == int(os.getenv("GLOBAL_CONCURRENCY", 128))
        assert args.n_gpus_per_node == 8
        assert args.tensor_parallel_size == 4
        assert args.gateway_count == 4
        assert args.language_model_only is False
        assert args.disable_thinking is False
        raise ParsedDefaults

    monkeypatch.setattr(parallel_infer_verl.argparse.ArgumentParser, "parse_args", check_defaults)
    with pytest.raises(ParsedDefaults):
        parallel_infer_verl.main()


@pytest.mark.cpu
@pytest.mark.level0
def test_parallel_infer_verl_initializes_standalone_pool_and_builds_client(monkeypatch):
    events: list[str] = []
    fake_config = SimpleNamespace(transfer_queue=SimpleNamespace())

    def fake_init_standalone_pool():
        events.append("init_standalone_pool.remote")
        return "pool-ref"

    fake_handle = SimpleNamespace(init_standalone_pool=SimpleNamespace(remote=fake_init_standalone_pool))
    fake_client = object()

    def fake_create(*, config):
        assert config is fake_config
        events.append("LLMServerManager.create")
        return fake_handle

    def fake_build_client(manager_handle, config):
        assert manager_handle is fake_handle
        assert config is fake_config
        events.append("LLMServerManager.build_client")
        return fake_client

    def fake_ray_get(ref):
        assert ref == "pool-ref"
        events.append("ray.get")
        return 1

    adapter = Mock()
    adapter_create = Mock(return_value=adapter)

    monkeypatch.setattr(sys, "argv", ["parallel_infer_verl.py", "--task-config", "/unused.yaml", "--n", "1"])
    monkeypatch.setattr(parallel_infer_verl.ray, "init", Mock())
    monkeypatch.setattr(parallel_infer_verl.ray, "get", fake_ray_get)
    monkeypatch.setattr(parallel_infer_verl, "TaskConfigResolver", SimpleNamespace(from_file=Mock()))
    monkeypatch.setattr(parallel_infer_verl, "load_dataset", lambda *a, **kw: SimpleNamespace(to_list=lambda: [{}]))
    monkeypatch.setattr(parallel_infer_verl, "init_config", Mock(return_value=fake_config))
    monkeypatch.setattr(parallel_infer_verl, "tq", SimpleNamespace(init=Mock()))
    monkeypatch.setattr(
        parallel_infer_verl,
        "LLMServerManager",
        SimpleNamespace(create=fake_create, build_client=fake_build_client),
    )
    monkeypatch.setattr(
        parallel_infer_verl,
        "AgentFrameworkRolloutAdapter",
        SimpleNamespace(create=adapter_create),
    )
    monkeypatch.setattr(parallel_infer_verl, "_build_prompts", Mock(return_value="batch"))
    monkeypatch.setattr(
        parallel_infer_verl,
        "_read_rm_scores",
        lambda *a, **kw: {"scores": [1.0], "per_uid": {"u": [1.0]}, "uid_status": {"u": "finished"}},
    )
    monkeypatch.setattr(parallel_infer_verl, "_report", Mock())

    parallel_infer_verl.main()

    assert events == [
        "LLMServerManager.create",
        "init_standalone_pool.remote",
        "ray.get",
        "LLMServerManager.build_client",
    ]
    assert adapter_create.call_args.kwargs["llm_client"] is fake_client
    adapter.generate_sequences_and_wait.assert_called_once_with("batch")


@pytest.mark.cpu
@pytest.mark.level0
def test_framework_v2_parallel_infer_verl_initializes_standalone_pool_and_builds_client(monkeypatch):
    events: list[str] = []
    fake_config = OmegaConf.create({"transfer_queue": {}})

    def fake_init_standalone_pool():
        events.append("init_standalone_pool.remote")
        return "pool-ref"

    fake_handle = SimpleNamespace(init_standalone_pool=SimpleNamespace(remote=fake_init_standalone_pool))
    fake_client = object()

    def fake_create(*, config):
        assert config is fake_config
        events.append("LLMServerManager.create")
        return fake_handle

    def fake_build_client(manager_handle, config):
        assert manager_handle is fake_handle
        assert config is fake_config
        events.append("LLMServerManager.build_client")
        return fake_client

    def fake_ray_get(ref):
        assert ref == "pool-ref"
        events.append("ray.get")
        return 1

    adapter = Mock()
    adapter_create = Mock(return_value=adapter)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "parallel_infer_verl.py",
            "--data-path",
            "/tmp/data.parquet",
            "--model-path",
            "/tmp/model",
            "--task-config",
            "/unused.yaml",
            "--n",
            "1",
        ],
    )
    monkeypatch.setattr(parallel_infer_verl_v2.ray, "init", Mock())
    monkeypatch.setattr(parallel_infer_verl_v2.ray, "get", fake_ray_get)
    monkeypatch.setattr(parallel_infer_verl_v2.ray, "shutdown", Mock())
    monkeypatch.setattr(parallel_infer_verl_v2, "TaskConfigResolver", SimpleNamespace(from_file=Mock()))
    monkeypatch.setattr(
        parallel_infer_verl_v2,
        "load_dataset",
        lambda *a, **kw: SimpleNamespace(to_list=lambda: [{"prompt": [{"role": "user", "content": "hi"}]}]),
    )
    monkeypatch.setattr(parallel_infer_verl_v2, "init_config", Mock(return_value=fake_config))
    monkeypatch.setattr(
        parallel_infer_verl_v2,
        "tq",
        SimpleNamespace(init=Mock(), kv_batch_put=Mock(), close=Mock()),
    )
    monkeypatch.setattr(
        parallel_infer_verl_v2,
        "LLMServerManager",
        SimpleNamespace(create=fake_create, build_client=fake_build_client),
    )
    monkeypatch.setattr(
        parallel_infer_verl_v2,
        "VerlRolloutAdapter",
        SimpleNamespace(create=adapter_create),
    )
    monkeypatch.setattr(parallel_infer_verl_v2, "_wait_for_prompts", Mock(return_value=({"u": "finished"}, {})))
    monkeypatch.setattr(parallel_infer_verl_v2, "_read_rm_scores", Mock(return_value=([1.0], {"u": [1.0]})))
    monkeypatch.setattr(parallel_infer_verl_v2, "_report", Mock())

    parallel_infer_verl_v2.main()

    assert events == [
        "LLMServerManager.create",
        "init_standalone_pool.remote",
        "ray.get",
        "LLMServerManager.build_client",
    ]
    assert adapter_create.call_args.kwargs["llm_client"] is fake_client
    adapter.generate_sequences.assert_called_once()
