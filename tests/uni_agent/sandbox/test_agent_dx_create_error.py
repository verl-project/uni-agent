import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from uni_agent.sandbox import agent_dx

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


@pytest.mark.parametrize("has_service_details", [True, False], ids=["scheduling", "only-request-id"])
def test_create_reason_reaches_startup_summary(monkeypatch, caplog, has_service_details):
    if has_service_details:
        error = RuntimeError("scheduling deadline: insufficient CPU\nAuthorization: Bearer private-token")
        error.code = "DEADLINE_EXCEEDED"
        error.stage = "scheduling"
        error.status_code = 504
        error.environment_id = "env-test"
        error.outcome = "not_started"
        error.retry = "never"
    else:
        error = RuntimeError("connection closed before final event")
        error.environment_id = ""
    error.request_id = "create-test"
    sdk = SimpleNamespace(
        Environment=Mock(side_effect=error),
        ConnectionConfig=object,
        SDK_CAPABILITIES=agent_dx._REQUIRED_CAPABILITIES,
    )
    monkeypatch.setattr(agent_dx, "_load_sdk", lambda: sdk)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    sandbox = agent_dx.AgentDxSandbox(image="test", connection=object())
    with pytest.raises(agent_dx.AgentDxSandboxError) as caught:
        asyncio.run(sandbox.__aenter__())
    message = str(caught.value)
    if has_service_details:
        for field in ("env-test", "DEADLINE_EXCEEDED", "504", "scheduling", "not_started", "never", "insufficient CPU"):
            assert field in message
    else:
        assert message == "Agent DX CREATE_FAILED (request_id=create-test): connection closed before final event"
    assert "\n" not in message
    assert "private-token" not in message
    assert f"sandbox failed to start after 3 attempts: {caught.value!r}" in caplog.text
    assert caught.value.__cause__ is error
    sdk.Environment.assert_called_once()


def test_older_sdk_empty_cause_is_visible_in_create_error():
    error = RuntimeError("environment create transport failed after 3 attempts: ")
    error.__cause__ = TimeoutError()
    sandbox_error = agent_dx.AgentDxSandboxError("CREATE_FAILED", create_error=error)
    assert str(sandbox_error).endswith("after 3 attempts: TimeoutError")
