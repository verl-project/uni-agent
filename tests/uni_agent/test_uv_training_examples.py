"""Check GPU launch commands without submitting jobs or installing GPU wheels."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = [pytest.mark.cpu, pytest.mark.level0]
ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("recipe", ["train_qwen3_moe.sh", "train_qwen3p5_dense.sh"])
@pytest.mark.parametrize("backend,sandbox", [("vllm", "vefaas"), ("sglang", "modal")])
def test_training_submission_preserves_locked_remote_environment(tmp_path, recipe, backend, sandbox):
    # Intercept the Ray CLI before it submits a job. Paths with spaces and
    # trailing Hydra arguments must survive both shell command boundaries.
    output = tmp_path / "submission.json"
    binary = tmp_path / "ray"
    binary.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['CAPTURE_SUBMISSION'], 'w') as f: json.dump(sys.argv[1:], f)\n"
    )
    binary.chmod(0o755)
    runtime = str(tmp_path / "private runtime.yaml")
    env = dict(
        os.environ,
        PATH=f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        CAPTURE_SUBMISSION=str(output),
        DATA_DIR=str(tmp_path / "model data"),
        RUNTIME_DIR=str(tmp_path / "training output"),
        RUNTIME_ENV=runtime,
        ROLLOUT_NAME=backend,
        UV_SANDBOX_EXTRA=sandbox,
    )
    env.pop("TRAIN_PYTHON", None)
    env.pop("UV_TASK_EXTRA", None)
    subprocess.run(
        ["bash", str(ROOT / "examples/quickstart/training" / recipe), "trainer.total_epochs=1"],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    args = json.loads(output.read_text())
    assert args[:2] == ["job", "submit"]
    assert args[args.index("--runtime-env") + 1] == runtime
    assert args[args.index("--working-dir") + 1] == "."
    remote = args[args.index("--") + 1 :]
    assert remote[:3] == ["env", "RAY_OVERRIDE_JOB_RUNTIME_ENV=1", "uv"]
    prefix = remote[3 : remote.index("python")]
    assert prefix[:2] == ["run", "--locked"]
    assert "--all-packages" in prefix
    assert prefix[prefix.index("--python") + 1] == "3.12"
    extras = [prefix[i + 1] for i, item in enumerate(prefix[:-1]) if item == "--extra"]
    assert set(extras) == {backend, "megatron", "swebench", sandbox}
    assert remote[3 + len(prefix) : 6 + len(prefix)] == ["python", "-m", "uni_agent.train"]
    configured = next(
        arg.split("=", 1)[1] for arg in args if arg.startswith("ray_kwargs.ray_init.runtime_env.py_executable=")
    )
    command = shlex.split(configured)[0]
    assert shlex.split(command) == ["uv", *prefix, "python"]
    assert args[-1] == "trainer.total_epochs=1"
    assert f"data.train_files={env['DATA_DIR']}/data/uni_agent/swe_rebench_filtered_1150.parquet" in args


def test_training_runtime_uses_project_dependencies():
    config = yaml.safe_load((ROOT / "examples/quickstart/training/runtime_env_uv.yaml").read_text())
    assert config["working_dir"] == "."
    assert not {"pip", "conda", "uv", "py_executable"}.intersection(config)
    assert "/.venv/" in config["excludes"]


@pytest.mark.parametrize(
    "mode,harness,sandbox,recipe",
    [
        ("sync", "toy", "auto", None),
        ("colocate_async", "toy", "auto", None),
        ("separate_async", "toy", "auto", None),
        ("sync", "react", "auto", "quickstart/training/task_config_react.yaml"),
        ("colocate_async", "react", "e2b", "quickstart/training/task_config_react.yaml"),
        ("separate_async", "mini_swe_agent", "openyuanrong", "mini_swe_agent/task_config_mini_swe_agent.yaml"),
        ("sync", "claude_code", "modal", "quickstart/training/task_config_claude_code.yaml"),
        ("sync", "claude_code", "openyuanrong", "claude_code_swe_task/task_config_claude_code_openyuanrong.yaml"),
        ("sync", "react", "docker", "custom.yaml"),
    ],
)
def test_qwen38_27b_prefix_recipe(tmp_path, mode, harness, sandbox, recipe):
    from hydra import compose, initialize_config_dir

    from uni_agent.train import configure_prefix_sampling

    # Only collect arguments. No GPU backend, Ray cluster or real checkpoint required.
    ray = tmp_path / "ray"
    ray.write_bytes(b"#!/usr/bin/env bash\nprintf '%s\\0' \"$@\"\n")
    ray.chmod(0o755)
    env = {
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "DATA_DIR": "/data",
        "RUNTIME_DIR": "/out",
        "TRAINER_MODE": mode,
        "TRAIN_PYTHON": "/opt/rocm/bin/python",
    }
    env.update(
        HARNESS=harness, SANDBOX=sandbox, TRAIN_FILE="/datasets/train.parquet", TEST_FILE="/datasets/val.parquet"
    )
    if harness == "toy":
        env.update(TOY_K="6", TASK_CONFIG="ignore.yaml", SANDBOX="e2b")
    if recipe == "custom.yaml":
        env["TASK_CONFIG"] = "examples/custom.yaml"
    # Copy only the 27B script to catch any dependency on a sibling launch script.
    script = tmp_path / "train_qwen3p8_27b.sh"
    script.write_bytes((ROOT / "examples/quickstart/training" / script.name).read_bytes())
    result = subprocess.run(
        [
            "bash",
            script.name,
            "++actor_rollout_ref.rollout.custom.agent_framework.prefix_sampling=true",
            *([] if harness == "toy" else ["trainer.total_training_steps=3"]),
        ],
        env=env,
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    args = result.stdout.decode().rstrip("\0").split("\0")
    entry = args.index("uni_agent.train")
    assert args[entry - 2 : entry] == [env["TRAIN_PYTHON"], "-m"]
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "verl/verl/trainer/config")):
        cfg = compose(config_name=args[entry + 1].split("=")[1], overrides=args[entry + 2 :])
    configure_prefix_sampling(cfg)
    ar = cfg.actor_rollout_ref
    if harness == "toy":
        task = ar.rollout.custom.agent_framework.agent_runners.task
        assert task.runner_fqn == "uni_agent.prefix_toy.run_toy"
        assert task.dispatch_mode == "inline_async"
        assert task.runner_kwargs.successes == 6
        assert "task_config_path" not in task.runner_kwargs
        assert "sandbox_provider" not in task.runner_kwargs
        assert cfg.data.train_files == cfg.data.val_files == "examples/prefix_sampling/toy.jsonl"
        assert (ROOT / cfg.data.train_files).is_file()
        assert cfg.data.train_batch_size == 16 and ar.rollout.n == 8
        assert ar.rollout.custom.agent_framework.rollout_dispatch_size == 8
        assert cfg.data.apply_chat_template_kwargs.enable_thinking is False
        assert cfg.trainer.total_training_steps == 1 and cfg.trainer.save_freq == -1
        assert ar.actor.optim.lr_warmup_steps == 0
        assert cfg.trainer.resume_mode == "disable"
        assert cfg.trainer.v1.sampler.custom_sampler.name == (
            "BudgetSyncBuffer" if mode == "sync" else "BudgetAsyncBuffer"
        )
        return
    assert cfg.data.train_files == env["TRAIN_FILE"]
    assert cfg.data.val_files == env["TEST_FILE"]
    runner = ar.rollout.custom.agent_framework.agent_runners.task.runner_kwargs
    assert runner.task_config_path == f"examples/{recipe}"
    assert runner.get("sandbox_provider") == (None if sandbox == "auto" else sandbox)
    assert cfg.trainer.v1.trainer_mode == mode
    assert cfg.trainer.total_training_steps == 3
    assert cfg.trainer.v1.sampler.custom_sampler.name == ("BudgetSyncBuffer" if mode == "sync" else "BudgetAsyncBuffer")
    assert cfg.ray_kwargs.ray_init.runtime_env.py_executable == env["TRAIN_PYTHON"]
    assert ar.model.path == "/data/models/Qwen3.8-27B"
    assert ar.rollout.multi_turn.format == "qwen3_coder"
    assert ar.rollout.max_model_len == 32768
    assert ar.rollout.tensor_model_parallel_size == 8
    assert not ar.model.mtp.enable and not ar.rollout.get("mtp", {}).get("enable", False)
    assert not ar.actor.use_dynamic_bsz and ar.actor.ppo_micro_batch_size_per_gpu == 1
    for worker in (ar.actor, ar.ref):
        assert worker.megatron.tensor_model_parallel_size == 2
        assert not worker.megatron.use_remove_padding
        assert not worker.megatron.sequence_parallel
        assert worker.megatron.override_transformer_config.attention_backend == "auto"
    assert cfg.trainer.n_gpus_per_node == 8
    assert cfg.trainer.nnodes == (2 if mode == "separate_async" else 4)
    if mode != "sync":
        assert cfg.trainer.v1[mode].num_warmup_batches == 0
    if mode == "separate_async":
        assert (ar.rollout.nnodes, ar.rollout.n_gpus_per_node) == (2, 8)
