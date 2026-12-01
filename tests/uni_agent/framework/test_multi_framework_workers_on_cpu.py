"""Unit tests for multi-worker `AgentFrameworkWorker` sharding in `uni_agent.framework.entry`."""

from __future__ import annotations

import os

os.environ["RAY_ENABLE_UV_RUN_RUNTIME_ENV"] = "0"

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import NonTensorData, NonTensorStack, TensorDict

from uni_agent.framework import entry
from uni_agent.gateway.manager import GatewayManager


class _FakeRemoteMethod:
    def __init__(self, name: str):
        self.name = name
        self.calls: list[tuple[tuple, dict]] = []

    def remote(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return f"{self.name}-ref-{len(self.calls)}"


class _FakeWorker:
    def __init__(self, *, config, gateway_manager, reward_loop_worker_handles=None, options=None):
        self.config = config
        self.gateway_manager = gateway_manager
        self.reward_loop_worker_handles = reward_loop_worker_handles
        self.options = options
        self.ready = _FakeRemoteMethod("ready")
        self.generate_sequences = _FakeRemoteMethod("generate_sequences")


class _FakeGatewayManager:
    def __init__(self, gateway_count: int = 8, offset: int = 0):
        self.gateway_count = gateway_count
        self.offset = offset

    def with_selection_offset(self, offset: int) -> _FakeGatewayManager:
        return _FakeGatewayManager(gateway_count=self.gateway_count, offset=offset % self.gateway_count)


@pytest.mark.cpu
@pytest.mark.level0
def test_resolve_num_workers_defaults_and_validation():
    assert entry._resolve_num_workers(OmegaConf.create({})) == 1
    assert (
        entry._resolve_num_workers(
            OmegaConf.create({"actor_rollout_ref": {"rollout": {"custom": {"agent_framework": {"num_workers": None}}}}})
        )
        == 1
    )
    assert (
        entry._resolve_num_workers(
            OmegaConf.create({"actor_rollout_ref": {"rollout": {"custom": {"agent_framework": {"num_workers": 4}}}}})
        )
        == 4
    )
    for bad in (0, -2, True, "4"):
        cfg = OmegaConf.create(
            {"actor_rollout_ref": {"rollout": {"custom": {"agent_framework": {"num_workers": bad}}}}}
        )
        with pytest.raises(ValueError, match="num_workers"):
            entry._resolve_num_workers(cfg)


@pytest.mark.cpu
@pytest.mark.level0
def test_worker_config_for_shard_divides_concurrency_without_mutating_source():
    cfg = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "custom": {
                        "agent_framework": {
                            "num_workers": 4,
                            "agent_runners": {
                                "task": {"max_concurrent_sessions": 10},
                                "small": {"max_concurrent_sessions": 2},
                                "unlimited": {"max_concurrent_sessions": 0},
                            },
                        }
                    }
                }
            }
        }
    )

    shards = [entry._worker_config_for_shard(cfg, worker_index=i, num_workers=4) for i in range(4)]

    # Exact sum for 10 across 4 workers: 3 + 3 + 2 + 2 = 10
    task_caps = [
        s.actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.max_concurrent_sessions for s in shards
    ]
    assert task_caps == [3, 3, 2, 2]
    # Small positive caps floor at 1 (never 0, which means unlimited)
    small_caps = [
        s.actor_rollout_ref.rollout.custom.agent_framework.agent_runners.small.max_concurrent_sessions for s in shards
    ]
    assert small_caps == [1, 1, 1, 1]
    # Unlimited (0) stays 0
    unlim_caps = [
        s.actor_rollout_ref.rollout.custom.agent_framework.agent_runners.unlimited.max_concurrent_sessions
        for s in shards
    ]
    assert unlim_caps == [0, 0, 0, 0]
    # Original config is untouched
    assert cfg.actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.max_concurrent_sessions == 10


@pytest.mark.cpu
@pytest.mark.level0
def test_split_prompts_tensordict_handles_non_divisible_and_small_batches():
    td = TensorDict(
        {
            "ids": torch.arange(70),
            "uid": NonTensorStack(*[f"u{i}" for i in range(70)]),
            "validate": NonTensorData(True),
            "global_steps": NonTensorData(10),
        },
        batch_size=[70],
    )

    chunks = entry._split_prompts(td, num_workers=8)
    assert [len(c) for c in chunks] == [9, 9, 9, 9, 9, 9, 8, 8]
    rebuilt_ids = torch.cat([c["ids"] for c in chunks])
    assert torch.equal(rebuilt_ids, torch.arange(70))
    for c in chunks:
        assert entry.tu.get(c, "validate") is True
        assert entry.tu.get(c, "global_steps") == 10

    # Batch smaller than num_workers yields len(prompts) chunks (no empty chunks)
    small = TensorDict({"ids": torch.arange(3), "global_steps": NonTensorData(1)}, batch_size=[3])
    small_chunks = entry._split_prompts(small, num_workers=8)
    assert [len(c) for c in small_chunks] == [1, 1, 1]

    # Single worker returns original object untouched
    assert entry._split_prompts(td, num_workers=1) == [td]


@pytest.mark.cpu
@pytest.mark.level0
def test_gateway_manager_with_selection_offset_staggers_selection():
    mgr = object.__new__(GatewayManager)
    mgr.gateways = ["g0", "g1", "g2", "g3", "g4", "g5", "g6", "g7"]
    mgr.gateway_count = 8
    mgr.active_sessions_per_gateway = [0] * 8
    mgr._session_to_gateway_index = {}
    mgr._gateway_offset = 0

    w0 = mgr.with_selection_offset(0)
    w1 = mgr.with_selection_offset(2)
    w2 = mgr.with_selection_offset(4)

    assert w0.gateways is mgr.gateways
    assert w1.gateways is mgr.gateways
    assert w0._select_gateway_index() == 0
    assert w1._select_gateway_index() == 2
    assert w2._select_gateway_index() == 4
    w1.active_sessions_per_gateway[2] = 1
    assert w1._select_gateway_index() == 3
    assert w0.active_sessions_per_gateway[2] == 0


@pytest.mark.cpu
@pytest.mark.level0
def test_adapter_create_and_dispatch_multi_worker(monkeypatch):
    created: list[_FakeWorker] = []

    class _FakeActorClass:
        @staticmethod
        def remote(**kwargs):
            w = _FakeWorker(**kwargs)
            created.append(w)
            return w

        @staticmethod
        def options(**opt_kwargs):
            class _Bound:
                @staticmethod
                def remote(**kwargs):
                    w = _FakeWorker(options=opt_kwargs, **kwargs)
                    created.append(w)
                    return w

            return _Bound

    ray_get_calls: list[object] = []

    def fake_get(ref, timeout=None):
        ray_get_calls.append(ref)
        return "ok"

    monkeypatch.setattr(entry, "AgentFrameworkWorker", _FakeActorClass)
    monkeypatch.setattr(entry, "build_gateway_manager", lambda *, config, llm_client: _FakeGatewayManager(8))
    monkeypatch.setattr(entry.ray, "get", fake_get)

    cfg = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "custom": {
                        "agent_framework": {
                            "num_workers": 4,
                            "gateway_count": 8,
                            "agent_runners": {"task": {"max_concurrent_sessions": 4096}},
                        }
                    }
                }
            }
        }
    )

    adapter = entry.AgentFrameworkRolloutAdapter.create(config=cfg, llm_client=object())
    assert len(created) == 4
    assert adapter.framework_workers == created
    assert adapter.framework_worker is created[0]
    assert [w.options for w in created] == [{"scheduling_strategy": "SPREAD"}] * 4
    assert [w.gateway_manager.offset for w in created] == [0, 2, 4, 6]
    assert [
        w.config.actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.max_concurrent_sessions
        for w in created
    ] == [1024, 1024, 1024, 1024]
    # Ready handshake waited on all 4 workers in one ray.get(list)
    assert len(ray_get_calls) == 1
    assert isinstance(ray_get_calls[0], list) and len(ray_get_calls[0]) == 4

    # Dispatch a 10-prompt batch across 4 workers -> [3, 3, 2, 2]
    adapter.generate_sequences(list(range(10)))
    assert [len(w.generate_sequences.calls[0][0][0]) for w in created] == [3, 3, 2, 2]

    # Small batches (< num_workers) rotate round-robin across workers
    adapter.generate_sequences([100])
    adapter.generate_sequences([200])
    assert len(created[0].generate_sequences.calls) == 2
    assert len(created[1].generate_sequences.calls) == 2
    assert len(created[2].generate_sequences.calls) == 1

    # generate_sequences_and_wait awaits all worker refs
    ray_get_calls.clear()
    adapter.generate_sequences_and_wait(list(range(8)))
    assert len(ray_get_calls) == 1
    assert isinstance(ray_get_calls[0], list) and len(ray_get_calls[0]) == 4
