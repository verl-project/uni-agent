"""Driver-side gateway manager: owns the gateway actor pool and routes sessions.

The manager spawns ``GatewayActor`` handles, injects the ``LLMServerClient``
backend into each, and tracks which actor owns each session so lifecycle calls
forward to the right actor through Ray remote methods.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping

import ray

from uni_agent.gateway.config import GatewayActorConfig
from verl.workers.rollout.llm_server import LLMServerClient


class GatewayManager:
    """Owns gateway actors and routes sessions to them.

    Spawns ``gateway_count`` actors over the injected ``LLMServerClient`` backend
    and tracks which actor owns each session so lifecycle calls reach it. Passing
    policy-name mappings for both ``llm_client`` and ``gateway_actor_config``
    are normalized by the shared ``GatewayActor`` implementation.
    """

    _pause_sandboxes = False
    control_timeout_s = 120

    def __init__(
        self,
        llm_client: LLMServerClient | Mapping[str, LLMServerClient],
        *,
        gateway_count: int,
        gateway_actor_config: GatewayActorConfig | Mapping[str, GatewayActorConfig] | None = None,
    ):
        if gateway_count <= 0:
            raise ValueError("gateway_count must be positive")
        if gateway_actor_config is None:
            raise ValueError("gateway_actor_config is required when gateway_count > 0")
        if isinstance(gateway_actor_config, Mapping) != isinstance(llm_client, Mapping):
            raise ValueError("llm_client and gateway_actor_config must both be policy mappings or both single values")

        from uni_agent.gateway.gateway import GatewayActor

        # Round-robin across alive CPU nodes so gateway actors do not all pack onto
        # the driver node under Ray's default PACK scheduling. Mirrors
        # AgentLoopWorker placement (verl/experimental/agent_loop/agent_loop.py).
        node_ids = [node["NodeID"] for node in ray.nodes() if node["Alive"] and node["Resources"].get("CPU", 0) > 0]
        if not node_ids:
            raise RuntimeError("No alive CPU nodes available for GatewayActor placement")

        self.gateways = [
            GatewayActor.options(
                scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                    node_id=node_ids[i % len(node_ids)],
                    soft=True,
                ),
            ).remote(gateway_actor_config, backend=llm_client)
            for i in range(gateway_count)
        ]
        ray.get([gateway.start.remote() for gateway in self.gateways])
        self.gateway_count = len(self.gateways)
        configs = gateway_actor_config.values() if isinstance(gateway_actor_config, Mapping) else [gateway_actor_config]
        partial = next((cfg.sandbox_pause for cfg in configs if (cfg.sandbox_pause or {}).get("enabled")), {})
        self._pause_sandboxes = bool(partial.get("enabled", False))
        if self._pause_sandboxes:
            # A drain can wait for generation, then an in-flight sandbox pause;
            # resume must additionally complete restore and the owner handshake.
            self.control_timeout_s = max(
                120, float(partial.get("drain_timeout_s", 60)) + 2 * float(partial.get("sandbox_timeout_s", 90)) + 30
            )
        self.active_sessions_per_gateway = [0 for _ in self.gateways]
        self._session_to_gateway_index: dict[str, int] = {}

    def _select_gateway_index(self) -> int:
        if not self.gateways:
            raise RuntimeError("No gateway actors configured")
        return min(range(len(self.gateways)), key=lambda index: self.active_sessions_per_gateway[index])

    def _get_gateway_index(self, session_id: str) -> int:
        gateway_index = self._session_to_gateway_index.get(session_id)
        if gateway_index is None:
            raise KeyError(session_id)
        return gateway_index

    def _get_gateway(self, session_id: str):
        gateway_index = self._get_gateway_index(session_id)
        return self.gateways[gateway_index], gateway_index

    async def create_session(self, session_id: str, **kwargs):
        """Create a session on the least-loaded actor, record the route, and return its handle."""
        gateway_index = self._select_gateway_index()
        gateway = self.gateways[gateway_index]
        # Reserve the slot synchronously, before the await. Sessions are created
        # concurrently on one event loop; if the counter were bumped after the
        # await, every coroutine in a burst would read the same stale counts and
        # ``min`` would funnel them all onto the lowest-index gateway. Roll back
        # if the remote create fails so a failed session does not inflate the
        # load estimate.
        self._session_to_gateway_index[session_id] = gateway_index
        self.active_sessions_per_gateway[gateway_index] += 1
        try:
            handle = await gateway.create_session.remote(session_id=session_id, **kwargs)
            if self._pause_sandboxes:
                handle.lifecycle_owner = gateway
            return handle
        except BaseException:
            self.active_sessions_per_gateway[gateway_index] -= 1
            self._session_to_gateway_index.pop(session_id, None)
            raise

    async def finalize_session(self, session_id: str):
        """Finalize a session on its owning actor, release the route, and return its trajectories."""
        gateway, gateway_index = self._get_gateway(session_id)
        trajectories = await gateway.finalize_session.remote(session_id=session_id)
        self._session_to_gateway_index.pop(session_id, None)
        self.active_sessions_per_gateway[gateway_index] -= 1
        return trajectories

    async def abort_session(self, session_id: str) -> None:
        """Abort a routed session on its owning actor and release the route."""
        gateway, gateway_index = self._get_gateway(session_id)
        await gateway.abort_session.remote(session_id=session_id)
        self._session_to_gateway_index.pop(session_id, None)
        self.active_sessions_per_gateway[gateway_index] -= 1

    async def shutdown(self) -> None:
        """Stop owned gateway actors and clear routing state."""
        if self.gateways:
            await asyncio.gather(*(gateway.shutdown.remote() for gateway in self.gateways))
        self.gateways = []
        self.gateway_count = 0
        self.active_sessions_per_gateway = []
        self._session_to_gateway_index = {}

    async def wait_failure(self, session_id: str):
        gateway, _ = self._get_gateway(session_id)
        return await gateway.lifecycle_control.remote("wait_failure", session_id=session_id)
