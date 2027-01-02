"""``agent_framework.max_failed_session_ratio`` decides whether a prompt with failed sessions is kept."""

import asyncio
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from uni_agent.framework_v2.verl_adapter import adapter as adapter_module
from uni_agent.framework_v2.verl_adapter import worker as worker_module
from uni_agent.framework_v2.verl_adapter.adapter import VerlRolloutAdapter
from uni_agent.framework_v2.verl_adapter.worker import VerlRolloutWorker


def _adapter(**settings) -> VerlRolloutAdapter:
    config = OmegaConf.create(
        {"actor_rollout_ref": {"rollout": {"agent": {"num_workers": 2}}}, "agent_framework": settings}
    )
    return VerlRolloutAdapter(config, llm_client=None)


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize(
    ("ratio", "n", "failed", "status"),
    [
        (0.0, 8, 0, "finished"),
        (0.0, 8, 1, "failure"),
        (0.25, 8, 2, "finished"),  # exactly at the ratio
        (0.25, 8, 3, "failure"),
        (0.29, 100, 29, "finished"),  # 0.29 * 100 is slightly below 29 in floating point
        (1.0, 8, 7, "finished"),
        (1.0, 8, 8, "failure"),  # nothing left to train on
        (1.0, 1, 1, "failure"),
    ],
)
def test_prompt_status_follows_the_ratio(monkeypatch, ratio, n, failed, status):
    statuses = []

    class FakeTQ:
        async def async_kv_put(self, *, key, partition_id, tag):
            statuses.append((key, partition_id, tag["status"]))

    async def run_session(source):
        if source.session_index < failed:
            raise RuntimeError("session failed")

    worker = object.__new__(VerlRolloutWorker)
    worker.rollout = SimpleNamespace(n=n)
    worker._max_failed_session_ratio = ratio
    monkeypatch.setattr(worker_module, "tq", FakeTQ())
    monkeypatch.setattr(worker, "_build_sampling_params", lambda validation, do_sample: {})
    monkeypatch.setattr(worker, "_run_session", run_session)

    asyncio.run(worker._run_prompt({"uid": "p"}, step=1, validation=False))
    assert statuses == [("p", "train", "running"), ("p", "train", status)]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize("ratio", [-0.1, 1.1, float("nan")])
def test_ratio_outside_zero_to_one_is_rejected(ratio):
    with pytest.raises(ValueError, match="max_failed_session_ratio must be between 0 and 1"):
        _adapter(max_failed_session_ratio=ratio)


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize(("settings", "expected"), [({}, 0.0), ({"max_failed_session_ratio": 0.25}, 0.25)])
def test_adapter_passes_the_ratio_to_every_worker(monkeypatch, settings, expected):
    received = []

    class FakeWorkerClass:
        @classmethod
        def options(cls, **kwargs):
            return cls

        @classmethod
        def remote(cls, **kwargs):
            received.append(kwargs["max_failed_session_ratio"])
            return SimpleNamespace(__ray_ready__=SimpleNamespace(remote=lambda: None))

    adapter = _adapter(**settings)
    adapter.agent_loop_workers_class = FakeWorkerClass
    adapter.gateway_manager = FakeWorkerClass.remote(max_failed_session_ratio=None)
    received.clear()
    node = {"NodeID": "0" * 56, "Alive": True, "Resources": {"CPU": 1}}
    monkeypatch.setattr(adapter_module.ray, "nodes", lambda: [node])
    monkeypatch.setattr(adapter_module.ray, "get", lambda refs, timeout=None: refs)

    adapter._init_agent_loop_workers()
    assert received == [expected, expected]
