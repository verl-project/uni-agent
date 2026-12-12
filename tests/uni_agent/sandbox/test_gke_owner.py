"""Owner references from the run's head pod onto its warm pools, templates and claims, against a fake cluster."""

import copy
from types import SimpleNamespace

import pytest

from uni_agent.sandbox import gke
from uni_agent.sandbox.gke import GKEAgentSandbox, _FleetSettings

_CONSTANTS = SimpleNamespace(
    GROUP="extensions.agents.x-k8s.io",
    VERSION="v1beta1",
    WARMPOOLS_PLURAL="sandboxwarmpools",
    TEMPLATES_PLURAL="sandboxtemplates",
    CLAIMS_PLURAL="sandboxclaims",
)


class _ApiError(Exception):
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.status = status


class _FakeCustomApi:
    """Namespaced custom objects with resourceVersion checks on merge patches."""

    def __init__(self):
        self.objects = {}
        self.gets = 0
        self.patches = []
        self.creates = []
        self.conflicts_left = 0

    def create(self, plural, name, owner_refs=None):
        meta = {"name": name, "resourceVersion": "1", "ownerReferences": owner_refs}
        self.objects[(plural, name)] = {"metadata": meta}

    def create_namespaced_custom_object(self, group, version, namespace, plural, body):
        """The SDK's way of creating a claim: the whole object in one request, keyword arguments."""
        self.creates.append((plural, copy.deepcopy(body)))
        meta = {"resourceVersion": "1", "ownerReferences": None, **copy.deepcopy(body["metadata"])}
        self.objects[(plural, meta["name"])] = {"metadata": meta, "spec": copy.deepcopy(body.get("spec", {}))}
        return copy.deepcopy(self.objects[(plural, meta["name"])])

    def get_namespaced_custom_object(self, group, version, namespace, plural, name):
        self.gets += 1
        return copy.deepcopy(self.objects[(plural, name)])

    def patch_namespaced_custom_object(self, group, version, namespace, plural, name, body):
        self.patches.append((plural, name, copy.deepcopy(body)))
        obj = self.objects[(plural, name)]
        meta = body.get("metadata", {})
        if self.conflicts_left:
            self.conflicts_left -= 1
            obj["metadata"]["resourceVersion"] = str(int(obj["metadata"]["resourceVersion"]) + 1)
            raise _ApiError(409)
        if meta.get("resourceVersion") not in (None, obj["metadata"]["resourceVersion"]):
            raise _ApiError(409)
        if "ownerReferences" in meta:
            obj["metadata"]["ownerReferences"] = meta["ownerReferences"]
        if "spec" in body:
            obj.setdefault("spec", {}).update(body["spec"])
        obj["metadata"]["resourceVersion"] = str(int(obj["metadata"]["resourceVersion"]) + 1)


class _FakeCoreApi:
    def __init__(self, pods):
        self.pods = pods  # {(name, namespace): uid}
        self.reads = 0

    def read_namespaced_pod(self, name, namespace):
        self.reads += 1
        if (name, namespace) not in self.pods:
            raise _ApiError(404)
        return SimpleNamespace(metadata=SimpleNamespace(name=name, uid=self.pods[(name, namespace)]))


class _FakeFleet:
    """Creates pools, templates and claims in the fake API the way the SDK names them."""

    def __init__(self, cluster):
        self.cluster = cluster
        self.registry = SimpleNamespace(get=lambda name: cluster)
        self.config = SimpleNamespace(
            pool_name=lambda image: f"pool-{image}", template_name=lambda image: f"tmpl-{image}"
        )
        self.plan_ = None
        self._claims = 0

    def load_tasks(self, tasks):
        self._planned = {task.image for task in tasks}

    def plan(self):
        self.plan_ = SimpleNamespace(for_image=lambda image: image if image in self._planned else None)

    def add_tasks(self, tasks):
        self._planned |= {task.image for task in tasks}

    def _ensure_pool(self, image):
        api = self.cluster.custom_api
        for plural, name in (
            (_CONSTANTS.WARMPOOLS_PLURAL, f"pool-{image}"),
            (_CONSTANTS.TEMPLATES_PLURAL, f"tmpl-{image}"),
        ):
            if (plural, name) not in api.objects:
                api.create(plural, name)

    def warm_images(self, images, replicas_override=None, wait=True):
        for image in images:
            self._ensure_pool(image)

    def wait_pools_ready(self, images, timeout=None, replicas=None):
        return dict.fromkeys(images, True)

    def unwarm_images(self, images):
        for image in images:
            self.cluster.custom_api.objects.pop((_CONSTANTS.WARMPOOLS_PLURAL, f"pool-{image}"), None)
            self.cluster.custom_api.objects.pop((_CONSTANTS.TEMPLATES_PLURAL, f"tmpl-{image}"), None)

    def acquire(self, task):
        self._ensure_pool(task.image)  # an on-demand pool for a cold start
        self._claims += 1
        name = f"claim-{self._claims}"
        helper = getattr(self.cluster, "k8s_helper", None)
        if helper is None:  # an SDK that does not create claims through K8sHelper
            self.cluster.custom_api.create(_CONSTANTS.CLAIMS_PLURAL, name)
        else:
            helper.custom_objects_api.create_namespaced_custom_object(
                group=_CONSTANTS.GROUP,
                version=_CONSTANTS.VERSION,
                namespace=self.cluster.namespace,
                plural=_CONSTANTS.CLAIMS_PLURAL,
                body={
                    "kind": "SandboxClaim",
                    "metadata": {"name": name, "labels": {"a": "b"}},
                    "spec": {"warmPoolRef": {}},
                },
            )
        return SimpleNamespace(claim_name=name, cluster_name="default")


@pytest.fixture
def cluster(monkeypatch):
    cluster = SimpleNamespace(
        namespace="r-run",
        custom_api=_FakeCustomApi(),
        core_api=_FakeCoreApi({("head-0", "r-run"): "uid-head", ("head-other", "r-other"): "uid-other"}),
    )
    # Like the SDK's cluster: its K8sHelper shares the cluster's custom objects client.
    cluster.k8s_helper = SimpleNamespace(custom_objects_api=cluster.custom_api)
    fleet = _FakeFleet(cluster)
    cluster.fleet = fleet
    sdk = SimpleNamespace(rl=SimpleNamespace(constants=_CONSTANTS, Task=lambda id, image: SimpleNamespace(image=image)))
    monkeypatch.setattr(gke, "_load_sdk", lambda: sdk)
    monkeypatch.setattr(gke, "_get_fleet", lambda settings: fleet)
    for cache in ("_FLEETS", "_COLD_STARTED", "_OWNER_REFS", "_OWNED_IMAGES"):
        monkeypatch.setattr(gke, cache, {})
    for var in ("SANDBOX_RUN_ID", "SANDBOX_NAMESPACE", "SANDBOX_OWNER_POD", "NODE_SELECTOR_KEY"):
        monkeypatch.delenv(var, raising=False)
    return cluster


_HEAD = {"apiVersion": "v1", "kind": "Pod", "name": "head-0", "uid": "uid-head"}


def _owners(cluster, plural, name):
    return cluster.custom_api.objects[(plural, name)]["metadata"]["ownerReferences"]


def _kwargs(**extra):
    return {"namespace": "r-run", "run_id": "run-a", **extra}


@pytest.mark.cpu
@pytest.mark.level0
def test_without_owner_pod_nothing_is_owned_and_claims_still_expire(cluster):
    GKEAgentSandbox.prewarm({"img": 2}, **_kwargs())
    gke._claim(_FleetSettings.resolve(**_kwargs()), "img", 60)
    assert _owners(cluster, "sandboxwarmpools", "pool-img") is None
    assert _owners(cluster, "sandboxtemplates", "tmpl-img") is None
    assert _owners(cluster, "sandboxclaims", "claim-1") is None
    assert cluster.custom_api.objects[("sandboxclaims", "claim-1")]["spec"]["lifecycle"]["shutdownPolicy"] == "Delete"
    assert cluster.core_api.reads == 0


@pytest.mark.cpu
@pytest.mark.level0
def test_prewarmed_pool_template_and_claim_get_the_head_pod_as_owner(cluster):
    GKEAgentSandbox.prewarm({"img": 2}, **_kwargs(owner_pod="head-0"))
    gke._claim(_FleetSettings.resolve(**_kwargs(owner_pod="head-0")), "img", 60)
    assert _owners(cluster, "sandboxwarmpools", "pool-img") == [_HEAD]
    assert _owners(cluster, "sandboxtemplates", "tmpl-img") == [_HEAD]
    assert _owners(cluster, "sandboxclaims", "claim-1") == [_HEAD]
    # The claim gets its owner and shutdown time in its create request: the namespace role may not allow a patch.
    assert not [p for p in cluster.custom_api.patches if p[0] == "sandboxclaims"]
    (created,) = [body for plural, body in cluster.custom_api.creates if plural == "sandboxclaims"]
    assert created["metadata"] == {"name": "claim-1", "labels": {"a": "b"}, "ownerReferences": [_HEAD]}
    assert created["spec"]["warmPoolRef"] == {}
    assert created["spec"]["lifecycle"]["shutdownPolicy"] == "Delete"
    assert cluster.core_api.reads == 1  # the owner pod is read once per run and process


@pytest.mark.cpu
@pytest.mark.level0
def test_owner_pod_from_environment(cluster, monkeypatch):
    monkeypatch.setenv("SANDBOX_OWNER_POD", "head-0")
    GKEAgentSandbox.prewarm({"img": 1}, **_kwargs())
    assert _owners(cluster, "sandboxwarmpools", "pool-img") == [_HEAD]


@pytest.mark.cpu
@pytest.mark.level0
def test_cold_start_pool_gets_the_owner(cluster):
    gke._claim(_FleetSettings.resolve(**_kwargs(owner_pod="head-0")), "cold", 60)
    assert _owners(cluster, "sandboxwarmpools", "pool-cold") == [_HEAD]
    assert _owners(cluster, "sandboxtemplates", "tmpl-cold") == [_HEAD]
    assert _owners(cluster, "sandboxclaims", "claim-1") == [_HEAD]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize("owner_pod", ["missing", "head-other"], ids=["no-such-pod", "pod-in-another-namespace"])
def test_unverified_owner_pod_is_never_set(cluster, caplog, owner_pod):
    """An owner that does not exist in the namespace would get the objects garbage-collected at once."""
    GKEAgentSandbox.prewarm({"img": 1, "img2": 1}, **_kwargs(owner_pod=owner_pod))
    gke._claim(_FleetSettings.resolve(**_kwargs(owner_pod=owner_pod)), "img", 60)
    for plural, name in (
        ("sandboxwarmpools", "pool-img"),
        ("sandboxtemplates", "tmpl-img"),
        ("sandboxclaims", "claim-1"),
    ):
        assert _owners(cluster, plural, name) is None
    assert cluster.core_api.reads == 1  # the failed read is remembered, not retried per object
    assert "Could not read owner pod" in caplog.text


@pytest.mark.cpu
@pytest.mark.level0
def test_existing_owner_references_are_kept(cluster):
    other = {"apiVersion": "v1", "kind": "ConfigMap", "name": "keep-me", "uid": "uid-cm"}
    cluster.custom_api.create("sandboxwarmpools", "pool-img", owner_refs=[other])
    cluster.custom_api.create("sandboxtemplates", "tmpl-img", owner_refs=[other, _HEAD])
    GKEAgentSandbox.prewarm({"img": 1}, **_kwargs(owner_pod="head-0"))
    assert _owners(cluster, "sandboxwarmpools", "pool-img") == [other, _HEAD]
    assert _owners(cluster, "sandboxtemplates", "tmpl-img") == [other, _HEAD]
    assert not [p for p in cluster.custom_api.patches if p[0] == "sandboxtemplates"]  # already owned: no patch


@pytest.mark.cpu
@pytest.mark.level0
def test_conflicting_update_is_retried(cluster):
    cluster.custom_api.conflicts_left = 1
    GKEAgentSandbox.prewarm({"img": 1}, **_kwargs(owner_pod="head-0"))
    assert _owners(cluster, "sandboxwarmpools", "pool-img") == [_HEAD]


@pytest.mark.cpu
@pytest.mark.level0
def test_a_pool_the_controller_keeps_updating_is_retried_with_a_pause(cluster, monkeypatch):
    """Seen live: a fresh pool conflicted three times in a row while the controller was still updating it."""
    pauses = []
    monkeypatch.setattr(gke.time, "sleep", pauses.append)
    cluster.custom_api.conflicts_left = 6
    GKEAgentSandbox.prewarm({"img": 1}, **_kwargs(owner_pod="head-0"))
    assert _owners(cluster, "sandboxwarmpools", "pool-img") == [_HEAD]
    assert pauses == [0.1, 0.2, 0.4, 0.8, 1.6, 2.0]  # doubling, capped


@pytest.mark.cpu
@pytest.mark.level0
def test_an_image_whose_owner_could_not_be_set_is_tried_again(cluster, monkeypatch, caplog):
    monkeypatch.setattr(gke.time, "sleep", lambda seconds: None)
    kwargs = _kwargs(owner_pod="head-0")
    cluster.custom_api.conflicts_left = 10**6
    GKEAgentSandbox.prewarm({"img": 1}, **kwargs)
    assert _owners(cluster, "sandboxwarmpools", "pool-img") is None
    assert "it kept changing" in caplog.text
    # The controller settles; the next warm or claim of the image sets the owner.
    cluster.custom_api.conflicts_left = 0
    gke._claim(_FleetSettings.resolve(**kwargs), "img", 60)
    assert _owners(cluster, "sandboxwarmpools", "pool-img") == [_HEAD]
    assert _owners(cluster, "sandboxtemplates", "tmpl-img") == [_HEAD]


@pytest.mark.cpu
@pytest.mark.level0
def test_a_failed_template_keeps_the_image_pending(cluster, monkeypatch):
    kwargs = _kwargs(owner_pod="head-0")
    real_patch = cluster.custom_api.patch_namespaced_custom_object
    failures = {"left": 1}

    def flaky_patch(group, version, namespace, plural, name, body):
        if plural == "sandboxtemplates" and failures["left"]:
            failures["left"] -= 1
            raise _ApiError(500)
        return real_patch(group, version, namespace, plural, name, body)

    monkeypatch.setattr(cluster.custom_api, "patch_namespaced_custom_object", flaky_patch)
    GKEAgentSandbox.prewarm({"img": 1}, **kwargs)
    assert _owners(cluster, "sandboxwarmpools", "pool-img") == [_HEAD]
    assert _owners(cluster, "sandboxtemplates", "tmpl-img") is None
    GKEAgentSandbox.prewarm({"img": 1}, **kwargs)
    assert _owners(cluster, "sandboxtemplates", "tmpl-img") == [_HEAD]
    assert "img" in gke._OWNED_IMAGES[_FleetSettings.resolve(**kwargs)]


@pytest.mark.cpu
@pytest.mark.level0
def test_pools_are_owned_once_per_process_and_again_after_unwarm(cluster):
    kwargs = _kwargs(owner_pod="head-0")
    GKEAgentSandbox.prewarm({"img": 1}, **kwargs)
    gets = cluster.custom_api.gets
    GKEAgentSandbox.prewarm({"img": 2}, **kwargs)
    assert cluster.custom_api.gets == gets  # nothing re-read for an image already owned
    GKEAgentSandbox.unwarm(["img"], **kwargs)
    GKEAgentSandbox.prewarm({"img": 1}, **kwargs)  # a new pool object under the same name
    assert _owners(cluster, "sandboxwarmpools", "pool-img") == [_HEAD]


@pytest.mark.cpu
@pytest.mark.level0
def test_claims_are_patched_when_the_sdk_does_not_create_them_through_k8s_helper(cluster):
    del cluster.k8s_helper
    gke._claim(_FleetSettings.resolve(**_kwargs(owner_pod="head-0")), "img", 60)
    assert _owners(cluster, "sandboxclaims", "claim-1") == [_HEAD]
    claim_patches = [body for plural, _, body in cluster.custom_api.patches if plural == "sandboxclaims"]
    assert len(claim_patches) == 1
    assert claim_patches[0]["metadata"]["ownerReferences"] == [_HEAD]
    assert "lifecycle" in claim_patches[0]["spec"]


@pytest.mark.cpu
@pytest.mark.level0
def test_only_claims_created_by_a_claim_call_are_changed(cluster):
    """Other objects, and claims created outside ``_claim`` (or after a failed one), go out unchanged."""
    settings = _FleetSettings.resolve(**_kwargs(owner_pod="head-0"))
    gke._claim(settings, "img", 60)
    api = cluster.k8s_helper.custom_objects_api
    assert isinstance(api, gke._ClaimCreateApi)
    api.create_namespaced_custom_object(
        group="g", version="v", namespace="r-run", plural="sandboxclaims", body={"metadata": {"name": "manual"}}
    )
    api.create_namespaced_custom_object(
        group="g", version="v", namespace="r-run", plural="sandboxwarmpools", body={"metadata": {"name": "p"}}
    )
    assert _owners(cluster, "sandboxclaims", "manual") is None
    assert _owners(cluster, "sandboxwarmpools", "p") is None
    assert "lifecycle" not in cluster.custom_api.objects[("sandboxclaims", "manual")]["spec"]

    def failing_acquire(task):
        raise RuntimeError("no capacity")

    cluster.fleet.acquire = failing_acquire
    with pytest.raises(RuntimeError):
        gke._claim(settings, "img", 60)
    assert gke._CLAIM_CREATE.extra is None
    del cluster.fleet.acquire
    gke._claim(settings, "img", 60)  # wrapped once, not once per claim
    assert cluster.k8s_helper.custom_objects_api is api


@pytest.mark.cpu
@pytest.mark.level0
def test_owner_set_by_the_sdk_is_kept(cluster):
    """Values the SDK already put in the request win over the run's."""
    sdk_owner = {"apiVersion": "v1", "kind": "ConfigMap", "name": "sdk", "uid": "uid-sdk"}
    gke._wrap_claim_create(cluster)
    gke._CLAIM_CREATE.extra = {"metadata": {"ownerReferences": [_HEAD]}, "spec": {"lifecycle": {"x": 1}}}
    try:
        cluster.k8s_helper.custom_objects_api.create_namespaced_custom_object(
            group="g",
            version="v",
            namespace="r-run",
            plural="sandboxclaims",
            body={"metadata": {"name": "c", "ownerReferences": [sdk_owner]}, "spec": {"lifecycle": {"y": 2}}},
        )
    finally:
        gke._CLAIM_CREATE.extra = None
    assert _owners(cluster, "sandboxclaims", "c") == [sdk_owner]
    assert cluster.custom_api.objects[("sandboxclaims", "c")]["spec"]["lifecycle"] == {"y": 2}
