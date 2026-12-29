"""Driver-side gateway manager: owns the gateway actor pool and routes sessions.

The manager spawns ``GatewayActor`` handles, injects the ``LLMServerClient``
backend into each, and tracks which actor owns each session so lifecycle calls
forward to the right actor through Ray remote methods.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Collection, Mapping

import ray
from ray.exceptions import ActorDiedError, RayActorError

from uni_agent.gateway.config import GatewayActorConfig
from verl.workers.rollout.llm_server import LLMServerClient

logger = logging.getLogger(__name__)


class GatewayManager:
    """Owns gateway actors and routes sessions to them.

    Spawns ``gateway_count`` actors over the injected ``LLMServerClient`` backend
    and tracks which actor owns each session so lifecycle calls reach it. Passing
    policy-name mappings for both ``llm_client`` and ``gateway_actor_config``
    are normalized by the shared ``GatewayActor`` implementation.
    """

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
        self.active_sessions_per_gateway = [0 for _ in self.gateways]
        self._session_to_gateway_index: dict[str, int] = {}
        self._dead_gateways: set[int] = set()

    def _select_gateway_index(self, unreachable: Collection[int] = ()) -> int:
        if not self.gateways:
            raise RuntimeError("No gateway actors configured")
        candidates = [index for index in range(len(self.gateways)) if index not in unreachable]
        return min(candidates, key=lambda index: self.active_sessions_per_gateway[index])

    def _get_gateway_index(self, session_id: str) -> int:
        gateway_index = self._session_to_gateway_index.get(session_id)
        if gateway_index is None:
            raise KeyError(session_id)
        return gateway_index

    def _get_gateway(self, session_id: str):
        gateway_index = self._get_gateway_index(session_id)
        return self.gateways[gateway_index], gateway_index

    async def create_session(self, session_id: str, **kwargs):
        """Create a session on the least-loaded reachable actor, record the route, and return its handle."""
        unreachable = set(self._dead_gateways)
        if len(unreachable) == len(self.gateways):
            unreachable.clear()  # none left: call them again so that the caller gets the actor error
        while True:
            gateway_index = self._select_gateway_index(unreachable)
            try:
                return await self._create_session_on(gateway_index, session_id, **kwargs)
            except RayActorError as error:
                # A dead actor fails at once and its count stays low, so it would attract every new session.
                unreachable.add(gateway_index)
                if isinstance(error, ActorDiedError):  # permanent, unlike ActorUnavailableError
                    self._dead_gateways.add(gateway_index)
                if len(unreachable) == len(self.gateways):
                    raise
                logger.warning(
                    "Gateway %d is unreachable (%s), trying another one", gateway_index, type(error).__name__
                )

    async def _create_session_on(self, gateway_index: int, session_id: str, **kwargs):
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
            return await gateway.create_session.remote(session_id=session_id, **kwargs)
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
        try:
            await gateway.abort_session.remote(session_id=session_id)
        except ActorDiedError:
            # The session is gone with its actor, so there is nothing left to abort later.
            self._release_session(session_id, gateway_index)
            raise
        self._release_session(session_id, gateway_index)

    def _release_session(self, session_id: str, gateway_index: int) -> None:
        if self._session_to_gateway_index.pop(session_id, None) is not None:
            self.active_sessions_per_gateway[gateway_index] -= 1

    async def shutdown(self) -> None:
        """Stop owned gateway actors and clear routing state."""
        if self.gateways:
            await asyncio.gather(*(gateway.shutdown.remote() for gateway in self.gateways))
        self.gateways = []
        self.gateway_count = 0
        self.active_sessions_per_gateway = []
        self._session_to_gateway_index = {}
        self._dead_gateways = set()
