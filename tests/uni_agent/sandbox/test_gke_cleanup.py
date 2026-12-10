"""GKEAgentSandbox.cleanup_run and the sandbox pod spec, against a fake agent-sandbox-rl SDK."""

from types import SimpleNamespace

import pytest

from uni_agent.sandbox import gke
from uni_agent.sandbox.gke import GKEAgentSandbox, _FleetSettings


class _FakeFleet:
    def __init__(self, *, teardown_error: Exception | None = None):
        self.teardown_calls = 0
        self._teardown_error = teardown_error

    def teardown(self):
        self.teardown_calls += 1
        if self._teardown_error is not None:
            raise self._teardown_error


@pytest.fixture
def sdk(monkeypatch):
    """A fake SDK whose reaper records its calls; the module's fleet caches start empty."""
    calls = []

    def reap(**kwargs):
        calls.append(kwargs)
        return {"claims": 3, "warmpools": 2, "pods": "requested (force) via 1 selector(s)"}

    fake = SimpleNamespace(reap=reap, reap_calls=calls)
    monkeypatch.setattr(gke, "_load_sdk", lambda: fake)
    monkeypatch.setattr(gke, "_FLEETS", {})
    monkeypatch.setattr(gke, "_COLD_STARTED", {})
    monkeypatch.setattr(gke, "_OWNER_REFS", {})
    monkeypatch.setattr(gke, "_OWNED_IMAGES", {})
    for var in ("SANDBOX_RUN_ID", "SANDBOX_NAMESPACE", "SANDBOX_OWNER_POD", "KUBERNETES_SERVICE_HOST"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("NODE_SELECTOR_KEY", raising=False)
    return fake


@pytest.mark.cpu
@pytest.mark.level0
def test_cleanup_run_refuses_without_run_id(sdk):
    with pytest.raises(ValueError, match="run_id"):
        GKEAgentSandbox.cleanup_run(namespace="ns")
    assert sdk.reap_calls == []


@pytest.mark.cpu
@pytest.mark.level0
def test_cleanup_run_reaps_run_from_env_without_a_fleet(sdk, monkeypatch):
    monkeypatch.setenv("SANDBOX_RUN_ID", "dsw-1")
    monkeypatch.setenv("SANDBOX_NAMESPACE", "r-abc")
    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "10.0.0.1")
    counts = GKEAgentSandbox.cleanup_run()
    assert counts["claims"] == 3
    assert sdk.reap_calls == [{"run_id": "dsw-1", "namespace": "r-abc", "in_cluster": True}]


@pytest.mark.cpu
@pytest.mark.level0
def test_cleanup_run_tears_down_only_its_own_fleet(sdk, monkeypatch):
    mine = _FleetSettings.resolve(namespace="ns", run_id="run-a")
    other = _FleetSettings.resolve(namespace="ns", run_id="run-b")
    my_fleet, other_fleet = _FakeFleet(), _FakeFleet()
    gke._FLEETS.update({mine: my_fleet, other: other_fleet})
    gke._COLD_STARTED.update({mine: {"img:1"}, other: {"img:2"}})
    deleted = []
    monkeypatch.setattr(gke, "_delete_cold_start_pools", lambda fleet, images: deleted.append((fleet, set(images))))

    GKEAgentSandbox.cleanup_run(namespace="ns", run_id="run-a")

    assert my_fleet.teardown_calls == 1
    assert deleted == [(my_fleet, {"img:1"})]
    assert other_fleet.teardown_calls == 0
    assert gke._FLEETS == {other: other_fleet}
    assert gke._COLD_STARTED == {other: {"img:2"}}
    assert sdk.reap_calls == [{"run_id": "run-a", "namespace": "ns", "in_cluster": False}]


@pytest.mark.cpu
@pytest.mark.level0
def test_cleanup_run_still_reaps_when_teardown_fails(sdk):
    settings = _FleetSettings.resolve(namespace="ns", run_id="run-a")
    gke._FLEETS[settings] = _FakeFleet(teardown_error=RuntimeError("api down"))
    GKEAgentSandbox.cleanup_run(namespace="ns", run_id="run-a")
    assert len(sdk.reap_calls) == 1
    assert settings not in gke._FLEETS


@pytest.mark.cpu
@pytest.mark.level0
def test_cleanup_run_twice_reaps_twice_and_tears_down_once(sdk):
    settings = _FleetSettings.resolve(namespace="ns", run_id="run-a")
    fleet = _FakeFleet()
    gke._FLEETS[settings] = fleet
    GKEAgentSandbox.cleanup_run(namespace="ns", run_id="run-a")
    GKEAgentSandbox.cleanup_run(namespace="ns", run_id="run-a")
    assert fleet.teardown_calls == 1
    assert len(sdk.reap_calls) == 2


@pytest.mark.cpu
@pytest.mark.level0
def test_cleanup_run_propagates_reaper_errors(sdk, monkeypatch):
    def failing_reap(**kwargs):
        raise RuntimeError("could not list claims")

    monkeypatch.setattr(sdk, "reap", failing_reap)
    with pytest.raises(RuntimeError, match="could not list claims"):
        GKEAgentSandbox.cleanup_run(namespace="ns", run_id="run-a")


def _fake_fleet_sdk():
    captured = {}

    def template_spec(**kwargs):
        captured["template"] = kwargs
        return kwargs

    rl = SimpleNamespace(
        SandboxFleet=lambda config: SimpleNamespace(config=config),
        FleetConfig=lambda **kwargs: kwargs,
        ClusterConfig=lambda **kwargs: kwargs,
        TemplateSpec=template_spec,
    )
    return SimpleNamespace(rl=rl), captured


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize(
    ("node_selector", "tolerations"),
    [
        ({}, None),
        (
            {"workload": "sandbox"},
            [{"key": "workload", "operator": "Equal", "value": "sandbox", "effect": "NoSchedule"}],
        ),
    ],
)
def test_sandbox_pods_have_no_termination_grace_period(monkeypatch, node_selector, tolerations):
    fake, captured = _fake_fleet_sdk()
    monkeypatch.setattr(gke, "_load_sdk", lambda: fake)
    gke._build_fleet(_FleetSettings.resolve(namespace="ns", run_id="run-a", node_selector=node_selector))
    pod_spec = captured["template"]["extra_pod_spec"]
    assert pod_spec["terminationGracePeriodSeconds"] == 0
    assert pod_spec.get("tolerations") == tolerations
