from types import SimpleNamespace

from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient


class NativeRoutingClient(FullyAsyncLLMServerClient):
    """Fake routing and server RPC only; inherit VERL generate unchanged."""

    def __init__(self, respond, *, budget=8, acquire=None):
        self.config = SimpleNamespace(
            actor_rollout_ref=SimpleNamespace(
                rollout=SimpleNamespace(
                    name="vllm",
                    full_determinism=False,
                    response_length=budget,
                )
            )
        )
        self.calls = []
        self.releases = []
        self.acquire_hook = acquire

        async def generate(**kwargs):
            self.calls.append({**kwargs, "sampling_params": dict(kwargs["sampling_params"])})
            return await respond(**kwargs)

        self.server = SimpleNamespace(generate=SimpleNamespace(remote=generate))

    async def _acquire_server(self, request_id, **extra):
        if self.acquire_hook is not None:
            await self.acquire_hook()
        return "server", self.server

    def _release_server(self, server_id, request_id=None):
        self.releases.append((server_id, request_id))
