import httpx
import pytest

from tests.uni_agent.support import FakeTokenizer, SequencedBackend
from uni_agent.gateway.config import GatewayActorConfig
from uni_agent.gateway.gateway import _GatewayActor
from uni_agent.gateway.manager import GatewayManager


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_session_activity_endpoint_updates_agent_finished_state():
    actor = _GatewayActor(GatewayActorConfig(tokenizer=FakeTokenizer()), SequencedBackend(["OK"]))
    actor._server_base_url = "http://test"
    handle = await actor.create_session("rollout")
    assert handle.activity_url == "http://test/sessions/rollout/activity"

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=actor._app), base_url="http://test") as client:
        response = await client.post("/sessions/rollout/activity", json={"agent_finished": True})
        assert response.status_code == 200
        assert response.json() == {"session_id": "rollout", "agent_finished": True}

        state = await actor.get_session_state("rollout")
        assert state["agent_finished"] is True

        response = await client.post("/sessions/rollout/activity", json={"agent_finished": False})
        assert response.status_code == 200
        assert (await actor.get_session_state("rollout"))["agent_finished"] is False

        response = await client.post("/sessions/rollout/activity", json={"agent_finished": "yes"})
        assert response.status_code == 400

        response = await client.post("/sessions/rollout/activity", content=b"not-json")
        assert response.status_code == 400

        response = await client.post("/sessions/unknown/activity", json={"agent_finished": True})
        assert response.status_code == 404

    await actor.abort_session("rollout")


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_tree_session_does_not_expose_activity_endpoint():
    actor = _GatewayActor(
        GatewayActorConfig(tokenizer=FakeTokenizer(), use_tree_trajectory_manager=True),
        SequencedBackend(["OK"]),
    )
    actor._server_base_url = "http://test"
    handle = await actor.create_session("tree")
    assert handle.activity_url is None

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=actor._app), base_url="http://test") as client:
        response = await client.post("/sessions/tree/activity", json={"agent_finished": True})
        assert response.status_code == 400

    await actor.abort_session("tree")


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_gateway_manager_get_session_state_routes_to_owning_gateway():
    class _RemoteMethod:
        def __init__(self, fn):
            self._fn = fn

        def remote(self, *args, **kwargs):
            return self._fn(*args, **kwargs)

    class _FakeGateway:
        def __init__(self):
            self.calls = []

        async def _get_state(self, *, session_id):
            self.calls.append(session_id)
            return {"session_id": session_id, "in_flight_requests": 0, "awaiting_external_followup": False}

        @property
        def get_session_state(self):
            return _RemoteMethod(self._get_state)

    gateways = [_FakeGateway(), _FakeGateway()]
    manager = GatewayManager.__new__(GatewayManager)
    manager.gateways = gateways
    manager.gateway_count = len(gateways)
    manager.active_sessions_per_gateway = [1, 1]
    manager._session_to_gateway_index = {"session-1": 1}

    state = await manager.get_session_state("session-1")

    assert state["session_id"] == "session-1"
    assert gateways[0].calls == []
    assert gateways[1].calls == ["session-1"]
