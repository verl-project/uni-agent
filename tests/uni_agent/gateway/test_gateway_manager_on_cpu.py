import asyncio
import os

os.environ["RAY_ENABLE_UV_RUN_RUNTIME_ENV"] = "0"

import httpx
import pytest
import ray

from tests.uni_agent.support import FakeTokenizer, RecordingLLMClient, SequencedBackend


@pytest.fixture(scope="session")
def ray_runtime():
    ray.init(ignore_reinit_error=True, include_dashboard=False)
    yield
    ray.shutdown()


class _FakeRemoteMethod:
    def __init__(self, fn):
        self._fn = fn

    def remote(self, *args, **kwargs):
        return self._fn(*args, **kwargs)


class _FakeGateway:
    """Minimal gateway stub whose create_session.remote yields at an await, so
    concurrent creates interleave the way real Ray RPCs do."""

    def __init__(self):
        self.created = []

    async def _create(self, session_id, **kwargs):
        await asyncio.sleep(0)  # yield the loop mid-create to expose select/increment races
        self.created.append(session_id)
        return session_id

    @property
    def create_session(self):
        return _FakeRemoteMethod(self._create)


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_gateway_manager_balances_concurrent_session_creation():
    """Concurrently created sessions must spread evenly across gateways. The
    selection counter has to be reserved before the create await; otherwise a
    burst of concurrent creates all read the same stale counts and pile onto the
    lowest-index gateway. Builds over fake gateways (no real spawn) to drive the
    routing logic deterministically.
    """
    from uni_agent.gateway.manager import GatewayManager

    gateways = [_FakeGateway() for _ in range(4)]
    # No real Ray spawn: drive the routing logic over injected fakes.
    manager = GatewayManager.__new__(GatewayManager)
    manager.gateways = gateways
    manager.gateway_count = len(gateways)
    manager.active_sessions_per_gateway = [0] * len(gateways)
    manager._session_to_gateway_index = {}
    manager._dead_gateways = set()

    await asyncio.gather(*(manager.create_session(f"session-{i}") for i in range(40)))

    counts = manager.active_sessions_per_gateway
    assert sum(counts) == 40
    assert max(counts) - min(counts) <= 1, counts
    assert [len(g.created) for g in gateways] == counts


@pytest.mark.cpu
@pytest.mark.level0
def test_gateway_manager_rejects_zero_gateway_count():
    """``GatewayManager`` raises ``ValueError`` when ``gateway_count=0``, rather
    than silently spawning a half-initialized manager."""
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.manager import GatewayManager

    with pytest.raises(ValueError, match="gateway_count must be positive"):
        GatewayManager(
            llm_client=object(),
            gateway_count=0,
            gateway_actor_config=GatewayActorConfig(tokenizer=object()),
        )


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_gateway_manager_round_robins_actors_across_alive_nodes(ray_runtime, monkeypatch):
    """gateway_count > 1 should distribute actors across alive CPU nodes round-robin."""
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.manager import GatewayManager

    fake_nodes = [
        {"NodeID": "a" * 56, "Alive": True, "Resources": {"CPU": 8.0}},
        {"NodeID": "b" * 56, "Alive": True, "Resources": {"CPU": 8.0}},
        {"NodeID": "c" * 56, "Alive": False, "Resources": {"CPU": 8.0}},
        {"NodeID": "d" * 56, "Alive": True, "Resources": {"GPU": 1.0}},
    ]
    monkeypatch.setattr("uni_agent.gateway.manager.ray.nodes", lambda: fake_nodes)

    captured_node_ids = []

    class _StubStartHandle:
        @staticmethod
        def remote():
            return ray.put(None)

    class _StubActorHandle:
        start = _StubStartHandle()

    class _RecordingActor:
        @classmethod
        def options(cls, *, scheduling_strategy):
            captured_node_ids.append(scheduling_strategy.node_id)
            return cls

        @classmethod
        def remote(cls, config, backend):
            return _StubActorHandle()

    monkeypatch.setattr("uni_agent.gateway.gateway.GatewayActor", _RecordingActor)

    manager = GatewayManager(
        llm_client=object(),
        gateway_count=5,
        gateway_actor_config=GatewayActorConfig(tokenizer=object()),
    )

    assert captured_node_ids == ["a" * 56, "b" * 56, "a" * 56, "b" * 56, "a" * 56], captured_node_ids
    assert len(manager.gateways) == 5
    # No shutdown call needed: stub actors have no real Ray state.


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_gateway_manager_finalizes_each_session_on_its_owning_gateway(ray_runtime):
    """create/finalize must route every session back to the same owning gateway
    across a multi-gateway pool. Two sessions land on different gateways and a
    routing-table mix-up would try to finalize an unknown session on the wrong actor.

    Asserts the manager's ownership routing (not the selection policy): any
    placement policy must still finalize a session on the gateway that created it.
    """
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.manager import GatewayManager

    manager = GatewayManager(
        llm_client=RecordingLLMClient("OK"),
        gateway_count=2,
        gateway_actor_config=GatewayActorConfig(tokenizer=FakeTokenizer()),
    )

    session_a = await manager.create_session("session-a")
    session_b = await manager.create_session("session-b")
    # Least-loaded routing places the two sessions on distinct gateways, so a
    # mis-routed finalize would hit the other session's gateway.
    assert session_a.base_url != session_b.base_url

    async with httpx.AsyncClient(timeout=5.0, trust_env=False) as client:
        for session, label in ((session_a, "a"), (session_b, "b")):
            chat = await client.post(
                f"{session.base_url}/chat/completions",
                json={"model": "m", "messages": [{"role": "user", "content": f"hi {label}"}]},
            )
            assert chat.status_code == 200

    trajectories_a = await manager.finalize_session("session-a")
    trajectories_b = await manager.finalize_session("session-b")

    assert len(trajectories_a) == 1
    assert len(trajectories_b) == 1

    await manager.shutdown()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_gateway_manager_default_chains_config_to_http_finalizes_subagent_before_updated_main(
    ray_runtime,
    monkeypatch,
):
    """Exercise default multi-chain behavior from config wiring through HTTP routes."""
    from omegaconf import OmegaConf

    from uni_agent.framework import entry as entry_module

    class _ModelConfig:
        tokenizer = FakeTokenizer()
        processor = None
        hf_config = None

    class _MultiTurnConfig:
        format = None

    class _RolloutConfig:
        name = None
        prompt_length = 2048
        response_length = 2048
        multi_turn = _MultiTurnConfig()

    monkeypatch.setattr(
        entry_module,
        "omega_conf_to_dataclass",
        lambda cfg: _RolloutConfig() if "multi_turn" in cfg else _ModelConfig(),
    )
    config = OmegaConf.create(
        {
            "data": {},
            "actor_rollout_ref": {
                "model": {},
                "rollout": {
                    "prompt_length": 2048,
                    "response_length": 2048,
                    "multi_turn": {"format": None},
                    "custom": {"agent_framework": {"gateway_count": 1}},
                },
            },
        }
    )
    manager = entry_module.build_gateway_manager(
        config=config,
        llm_client=SequencedBackend(["Mango", "Blue", "Apple"]),
    )

    try:
        session = await manager.create_session("session-manager-multiple-chains")
        main_first = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "name a fruit"},
        ]
        subagent = [
            {"role": "system", "content": "You are a focused subagent."},
            {"role": "user", "content": "name a color"},
        ]
        main_continuation = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "name a fruit"},
            {"role": "assistant", "content": "Mango"},
            {"role": "user", "content": "name another fruit"},
        ]

        async with httpx.AsyncClient(timeout=5.0, trust_env=False) as client:
            for messages in (main_first, subagent, main_continuation):
                chat = await client.post(
                    f"{session.base_url}/chat/completions",
                    json={"model": "m", "messages": messages},
                )
                assert chat.status_code == 200

        trajectories = await manager.finalize_session("session-manager-multiple-chains")

        assert len(trajectories) == 2
        decoded = [FakeTokenizer().decode(trajectory.response_ids) for trajectory in trajectories]
        assert decoded[0] == "Blue"
        assert decoded[1].startswith("Mango")
        assert decoded[1].endswith("Apple")
    finally:
        await manager.shutdown()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_gateway_manager_allows_independent_http_requests_when_coalescing_disabled(ray_runtime):
    """Opting out lets identical HTTP requests generate concurrently and both materialize."""
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.manager import GatewayManager
    from verl.workers.rollout.replica import TokenOutput

    class _BarrierBackend:
        def __init__(self):
            self.started = 0
            self.both_started = asyncio.Event()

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
            response_index = self.started
            self.started += 1
            if self.started == 2:
                self.both_started.set()
            await asyncio.wait_for(self.both_started.wait(), timeout=2)
            text = ["FIRST", "SECOND"][response_index]
            return TokenOutput(
                token_ids=[ord(char) for char in text],
                log_probs=[-0.1] * len(text),
                stop_reason="completed",
            )

    manager = GatewayManager(
        llm_client=_BarrierBackend(),
        gateway_count=1,
        gateway_actor_config=GatewayActorConfig(
            tokenizer=FakeTokenizer(), response_length=128, coalesce_reserved_exact_requests=False
        ),
    )

    try:
        session = await manager.create_session("session-manager-concurrent-http")
        payload = {"model": "m", "messages": [{"role": "user", "content": "same prompt"}]}
        async with httpx.AsyncClient(timeout=5.0, trust_env=False) as client:
            first, second = await asyncio.gather(
                client.post(f"{session.base_url}/chat/completions", json=payload),
                client.post(f"{session.base_url}/chat/completions", json=payload),
            )

        assert first.status_code == second.status_code == 200
        trajectories = await manager.finalize_session("session-manager-concurrent-http")
        assert sorted(FakeTokenizer().decode(trajectory.response_ids) for trajectory in trajectories) == [
            "FIRST",
            "SECOND",
        ]
    finally:
        await manager.shutdown()


async def _kill_gateway(gateway):
    async def wait_until_dead():
        while True:
            try:
                await gateway.__ray_ready__.remote()
            except ray.exceptions.ActorDiedError:
                return
            except ray.exceptions.ActorUnavailableError:
                pass
            await asyncio.sleep(0.05)

    ray.kill(gateway)  # returns before the actor is gone
    await asyncio.wait_for(wait_until_dead(), timeout=30)


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_gateway_manager_routes_new_sessions_around_a_dead_gateway(ray_runtime, caplog):
    """A dead gateway fails every call at once. It must not keep attracting new sessions because
    its session count is low, and its lost sessions must not stay counted."""
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.manager import GatewayManager

    manager = GatewayManager(
        llm_client=RecordingLLMClient(["ok"]),
        gateway_count=2,
        gateway_actor_config=GatewayActorConfig(tokenizer=FakeTokenizer()),
    )
    try:
        await asyncio.gather(*(manager.create_session(f"before-{i}") for i in range(4)))
        lost = [sid for sid, index in manager._session_to_gateway_index.items() if index == 0]
        assert len(lost) == 2
        await _kill_gateway(manager.gateways[0])
        for session_id in lost:
            with pytest.raises(ray.exceptions.ActorDiedError):
                await manager.abort_session(session_id)
        assert manager.active_sessions_per_gateway == [0, 2]

        await asyncio.gather(*(manager.create_session(f"after-{i}") for i in range(8)))
        assert manager.active_sessions_per_gateway == [0, 10]

        caplog.clear()
        await manager.create_session("dead-gateway-is-remembered")
        assert "unreachable" not in caplog.text
        assert manager.active_sessions_per_gateway == [0, 11]

        await _kill_gateway(manager.gateways[1])
        for session_id in ("nowhere-to-go", "still-nowhere-to-go"):
            with pytest.raises(ray.exceptions.RayActorError):
                await manager.create_session(session_id)
        assert manager.active_sessions_per_gateway == [0, 11]
    finally:
        for gateway in manager.gateways:
            ray.kill(gateway)


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_gateway_manager_keeps_the_route_when_a_gateway_is_temporarily_unavailable():
    """The actor may come back with the session still in it, so a later abort must be able to reach it."""
    from uni_agent.gateway.manager import GatewayManager

    replies = [ray.exceptions.ActorUnavailableError("connection lost", None), None]

    async def abort(session_id):
        reply = replies.pop(0)
        if reply is not None:
            raise reply

    gateway = _FakeGateway()
    gateway.abort_session = _FakeRemoteMethod(abort)
    manager = GatewayManager.__new__(GatewayManager)
    manager.gateways = [gateway]
    manager.active_sessions_per_gateway = [0]
    manager._session_to_gateway_index = {}
    manager._dead_gateways = set()

    await manager.create_session("session")
    with pytest.raises(ray.exceptions.ActorUnavailableError):
        await manager.abort_session("session")
    assert manager.active_sessions_per_gateway == [1]

    await manager.abort_session("session")
    assert manager.active_sessions_per_gateway == [0]
