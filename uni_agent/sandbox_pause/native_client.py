"""Sandbox barriers around VERL's unchanged partial-generation loop."""

from contextvars import ContextVar

from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient


class SandboxRolloutClient(FullyAsyncLLMServerClient):
    """Inherit token merging, budgets, logprobs and metadata from VERL.

    Only routing admission/release is intercepted. A returned attempt is not
    quiescent until VERL has merged it and reaches its next acquisition, or
    returns the completed response. No partial output is copied into this layer.
    """

    def __init__(self, client, lifecycle):
        if not isinstance(client, FullyAsyncLLMServerClient):
            raise TypeError("sandbox pause requires VERL FullyAsyncLLMServerClient")
        self.config = client.config
        self._client = client
        self.lifecycle = lifecycle
        self._request = ContextVar("sandbox_native_request")

    async def generate(self, request_id, **kwargs):
        request = self.lifecycle.begin_request(request_id)
        token = self._request.set((request_id, request))
        try:
            # VERL owns the complete resume loop and all TokenOutput fields.
            output = await super().generate(request_id, **kwargs)
            request.waiting = True
            self.lifecycle.touch()
            # Hold completed tool-call responses until sandbox restore is ready.
            await self.lifecycle.admitted(request_id)
            return output
        except Exception as exc:
            self.lifecycle.cancel(request_id, f"generation_failed: {type(exc).__name__}: {exc}")
            raise
        finally:
            self._request.reset(token)
            self.lifecycle.end_request(request_id, request)

    async def _acquire_server(self, request_id, **extra):
        session_id, request = self._request.get()
        while True:
            # On retries this hook runs AFTER VERL appended the previous output.
            request.waiting = True
            self.lifecycle.touch()
            await self.lifecycle.admitted(session_id)
            request.waiting = False
            request.active = True
            self.lifecycle.touch()
            try:
                server_id, server = await self._client._acquire_server(request_id, **extra)
            except BaseException:
                request.active = False
                self.lifecycle.touch()
                raise
            if not self.lifecycle.is_paused(session_id):
                return server_id, server
            # Admission may close while the load-balancer RPC is in flight.
            # Release its reservation and park without dispatching a generation.
            try:
                self._client._release_server(server_id, request_id=request_id)
            finally:
                request.active = False
                self.lifecycle.touch()

    def _release_server(self, server_id, request_id=None):
        try:
            self._client._release_server(server_id, request_id=request_id)
        finally:
            _, request = self._request.get()
            request.active = False
            # Keep waiting=False: native token merging still follows this hook.
            self.lifecycle.touch()
