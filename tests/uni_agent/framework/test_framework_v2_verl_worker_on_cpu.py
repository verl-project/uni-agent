"""CPU tests for framework_v2 VerlRolloutWorker TransferQueue session markers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from tensordict import TensorDict

from uni_agent.framework_v2.verl_adapter import worker as worker_mod
from uni_agent.framework_v2.verl_adapter.worker import VerlRolloutWorker, VerlSession
from uni_agent.gateway.session import Trajectory
from verl.trainer.ppo.v1 import tq_schema

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


class _FakeTQ:
    def __init__(self) -> None:
        self.puts: list[tuple[str, str, dict]] = []
        self.batch_puts: list[dict] = []

    async def async_kv_put(self, *, key, partition_id, tag, **kwargs):
        self.puts.append((key, partition_id, dict(tag)))

    async def async_kv_batch_put(self, **kwargs):
        self.batch_puts.append(kwargs)


class _NoopTrace:
    identity = {}

    def finish(self, **kwargs):
        pass


def _make_worker(*, run_episode_fn):
    worker = object.__new__(VerlRolloutWorker)
    worker.rollout = SimpleNamespace(
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        calculate_log_probs=False,
        n=1,
        val_kwargs=SimpleNamespace(temperature=0.0, top_p=1.0, top_k=-1, n=1),
        get=lambda key, default=None: default,
    )
    worker._max_concurrent_sessions = 0
    worker._semaphore = None
    worker._semaphore_loop = None
    worker.episode_runner = SimpleNamespace(runner_name="test-runner", run_episode=run_episode_fn)
    worker.reward_client = SimpleNamespace(score=_async_noop_score)
    worker.tq_encoder = SimpleNamespace(
        encode=lambda source, trajs: {
            "keys": [f"{source.uid}_{source.session_index}_0"],
            "fields": TensorDict({}, batch_size=[1]),
            "tags": [{"status": "success"}],
            "partition_id": source.partition_id,
        }
    )
    worker.background_tasks = set()
    return worker


async def _async_noop_score(source, request, episode):
    return "task"


@pytest.mark.asyncio
async def test_framework_v2_worker_writes_tq_schema_session_markers_on_success(monkeypatch):
    fake_tq = _FakeTQ()
    monkeypatch.setattr(worker_mod, "tq", fake_tq)
    monkeypatch.setattr(worker_mod, "agent_loop_session", lambda **kwargs: _NoopTrace())

    async def run_episode(request, **kwargs):
        return SimpleNamespace(
            trajectories=[Trajectory(prompt_ids=[1, 2], response_ids=[3], response_mask=[1])],
            dropped=[],
            log_dir=None,
            session_id=kwargs["session_id"],
            task_result=SimpleNamespace(finished=True),
        )

    worker = _make_worker(run_episode_fn=run_episode)
    source = VerlSession(
        uid="uid1",
        sample_fields={"raw_prompt": [{"role": "user", "content": "hi"}]},
        session_index=0,
        global_steps=3,
        partition_id="train",
        sampling_params={},
    )
    await worker._run_session(source)

    assert len(fake_tq.batch_puts) == 1
    assert fake_tq.puts == [
        (
            tq_schema.session_key("uid1", 0),
            "train",
            tq_schema.session_tag(tq_schema.SESSION_RUNNING, 0),
        ),
        (
            tq_schema.session_key("uid1", 0),
            "train",
            tq_schema.session_tag(tq_schema.SESSION_FINISHED, 0),
        ),
    ]


@pytest.mark.asyncio
async def test_framework_v2_worker_writes_session_failure_marker_and_pops_dispatch_index(monkeypatch):
    fake_tq = _FakeTQ()
    monkeypatch.setattr(worker_mod, "tq", fake_tq)
    monkeypatch.setattr(worker_mod, "agent_loop_session", lambda **kwargs: _NoopTrace())

    seen_fields: list[dict] = []

    async def failing_episode(request, **kwargs):
        seen_fields.append(dict(request.agent_input))
        raise RuntimeError("boom")

    worker = _make_worker(run_episode_fn=failing_episode)
    row = {
        "uid": "uid2",
        "raw_prompt": [{"role": "user", "content": "hi"}],
        "__dispatch_index__": 5,
    }
    await worker._run_prompt(row, step=1, validation=False)

    assert "__dispatch_index__" not in row
    assert seen_fields == [{"raw_prompt": [{"role": "user", "content": "hi"}]}]
    assert fake_tq.puts == [
        ("uid2", "train", {"status": "running"}),
        (
            tq_schema.session_key("uid2", 0),
            "train",
            tq_schema.session_tag(tq_schema.SESSION_RUNNING, 0),
        ),
        (
            tq_schema.session_key("uid2", 0),
            "train",
            tq_schema.session_tag(tq_schema.SESSION_FAILURE, 0),
        ),
        ("uid2", "train", {"status": "failure"}),
    ]
