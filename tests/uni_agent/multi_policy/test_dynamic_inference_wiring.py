"""Wiring tests: the controller's four-stage boundary and the trainer hooks.

Part 1 drives the real ``DynamicInferenceController`` against a fake outer
trainer with recording scheduler/executor fakes, asserting the stage ordering
invariants (I2) and the early-return deferral.
Part 2 drives the real ``MultiPolicyTrainer`` (built via ``__new__`` with
injected fakes, bypassing hydra config resolution) to verify the four wiring
points: init, on_step_end dispatch, metrics merge, cleanup ordering.
"""

import importlib.util
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest


def _ensure_attrs(name, **attrs):
    """Make ``name`` importable with the given attributes.

    Never shadows a real package; when another test file already installed a
    (possibly minimal) stub, only the missing attributes are added. Returns
    (freshly_installed_names, augmented_(module, attr)_pairs) for teardown.
    """
    mod = sys.modules.get(name)
    if mod is not None:
        augmented = []
        for key, value in attrs.items():
            if not hasattr(mod, key):
                setattr(mod, key, value)
                augmented.append((mod, key))
        return [], augmented
    try:
        if importlib.util.find_spec(name) is not None:
            return [], []          # the real package is importable; leave it be
    except ValueError:
        return [], []              # synthetic module without __spec__; unusable probe
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    sys.modules[name] = mod
    return [name], []


class _FakeOmegaConf:
    @staticmethod
    def is_config(cfg):
        return False

    @staticmethod
    def to_container(cfg, resolve=True):
        return cfg


def _install_import_stubs():
    """Stub modules the trainer imports at module level (no ray/numpy needed)."""
    installed, augmented = [], []
    for chunk in (
        _ensure_attrs("ray",
                      actor=SimpleNamespace(ActorHandle=object),
                      remote=lambda cls: cls,
                      util=SimpleNamespace(get_node_ip_address=lambda: "127.0.0.1")),
        _ensure_attrs("transfer_queue"),
        _ensure_attrs("numpy", ndarray=object),
        _ensure_attrs("omegaconf",
                      DictConfig=dict,
                      OmegaConf=_FakeOmegaConf,
                      open_dict=lambda cfg: None),
    ):
        installed.extend(chunk[0])
        augmented.extend(chunk[1])
    return installed, augmented


@pytest.fixture(autouse=True)
def _dependency_stubs():
    """Install import stubs only for the duration of each test in this module —
    installing them at collection time would leak fake modules into every other
    test file in the session."""
    installed, augmented = _install_import_stubs()
    yield
    for name in installed:
        sys.modules.pop(name, None)
    for mod, key in augmented:
        try:
            delattr(mod, key)
        except AttributeError:
            pass


from examples.multi_policy.dynamic_inference.controller import (  # noqa: E402
    BoundaryGate,
    DynamicInferenceController,
    PollLoop,
)
from examples.multi_policy.dynamic_inference.types import (  # noqa: E402
    BoundaryPlan,
    BorrowPlan,
    LendRecord,
    parse_scheduling_config,
)


# --------------------------------------------------------------------- fakes
class FakeOuterTrainer:
    """The surface of MultiPolicyTrainer that run_boundary touches."""

    def __init__(self, log, policies=("a", "b")):
        self.log = log
        self.policy_trainers = {
            name: SimpleNamespace(on_step_end=lambda name=name: self.log.append(("hook", name)))
            for name in policies
        }
        self.timing_raw = {}
        self._policy_pool = ThreadPoolExecutor(max_workers=len(policies))
        self.global_steps = 11
        self.replay_buffer = SimpleNamespace(get_sampleable_count=lambda: 7)

    def close(self):
        self._policy_pool.shutdown(wait=True)


class FakeScheduler:
    def __init__(self, log, plan):
        self.log = log
        self.plan = plan
        self.decide_calls = []
        self.active_lends = []

    def decide_early_returns(self):
        return []

    def decide(self, stats):
        self.decide_calls.append(stats)
        self.log.append(("decide", stats.step))
        return self.plan

    def metrics_snapshot(self):
        return {"swap_episodes": 3, "bottleneck": "a", "disabled": False}


class FakeExecutor:
    def __init__(self, log):
        self.log = log

    def assert_stable(self):
        pass

    def validate_membership(self):
        pass

    def return_(self, lend, step, early=False, **kwargs):
        self.log.append(("return", lend.lend_id, step, early))
        return True

    def borrow(self, borrow_plan, step, **kwargs):
        self.log.append(("borrow", borrow_plan.home_policy, borrow_plan.donor, step))
        return object()


def _lend(home="b", donor="a", lend_id=1):
    return LendRecord(lend_id=lend_id, home_policy=home, donor=donor,
                      home_replicas=[object()], guests=[object()], since_step=10)


def _controller(trainer, plan):
    controller = DynamicInferenceController.__new__(DynamicInferenceController)
    controller.config = parse_scheduling_config({"enable": True})
    controller.trainer = trainer
    controller.gate = BoundaryGate()
    controller.scheduler = FakeScheduler(trainer.log, plan)
    controller.scheduler.disabled = False
    controller.executor = FakeExecutor(trainer.log)
    controller.guest_engine = None
    controller.store = None
    controller.poll_loop = None
    controller.last_metrics = {}
    controller._last_step = 0
    return controller


def _run_boundary(controller, trainer):
    return controller.gate.run_exclusive(
        lambda: controller.run_boundary(trainer),
        blocking=True,
    )


# ------------------------------------------------------- boundary orchestration
class TestRunBoundary:
    def test_disabled_scheduler_returns_lends_before_policy_hooks(self):
        log = []
        trainer = FakeOuterTrainer(log)
        lend = _lend(lend_id=2, home="a", donor="b")
        controller = _controller(trainer, BoundaryPlan())
        controller.scheduler.active_lends.append(lend)
        controller.scheduler.disabled = True

        _run_boundary(controller, trainer)
        trainer.close()

        # Disabling scheduling still returns active lends before policy updates.
        first_hook = min(i for i, e in enumerate(log) if e[0] == "hook")
        assert log.index(("return", 2, 11, False)) < first_hook
        assert not any(event[0] == "borrow" for event in log)
        assert {e for e in log if e[0] == "hook"} == {("hook", "a"), ("hook", "b")}

    def test_existing_lend_is_kept_during_policy_hooks(self):
        log = []
        trainer = FakeOuterTrainer(log)
        lend = _lend()
        controller = _controller(trainer, BoundaryPlan())
        controller.scheduler.active_lends.append(lend)
        _run_boundary(controller, trainer)
        trainer.close()

        assert controller.scheduler.active_lends == [lend]
        assert sum(event[0] == "hook" for event in log) == 2
        assert not any(event[0] == "return" for event in log)

    def test_metrics_prefixed_and_stored(self):
        log = []
        trainer = FakeOuterTrainer(log)
        controller = _controller(trainer, BoundaryPlan())
        _run_boundary(controller, trainer)
        trainer.close()
        assert controller.last_metrics == {
            "dynamic_inference/swap_episodes": 3,
            "dynamic_inference/bottleneck": "a",
            "dynamic_inference/disabled": False,
        }

    def test_boundary_collects_policy_hook_timings(self):
        trainer = FakeOuterTrainer([])
        trainer.timing_raw["sample"] = 9.0
        for name, policy in trainer.policy_trainers.items():
            policy.on_step_end = lambda policy=policy: policy.timing_raw.update(update_weights=1.5)
        controller = _controller(trainer, BoundaryPlan())
        try:
            _run_boundary(controller, trainer)
        finally:
            trainer.close()
        assert trainer.timing_raw == {
            "sample": 9.0, "a/update_weights": 1.5, "b/update_weights": 1.5,
        }

    def test_boundary_waits_for_all_policy_hooks_when_one_fails(self):
        log = []
        trainer = FakeOuterTrainer(log)

        def hook(policy_name):
            log.append(("hook", policy_name))
            if policy_name == "a":
                raise RuntimeError("update failed")

        for name, policy in trainer.policy_trainers.items():
            policy.on_step_end = lambda name=name: hook(name)
        controller = _controller(trainer, BoundaryPlan())
        with pytest.raises(RuntimeError, match="update failed"):
            _run_boundary(controller, trainer)
        trainer.close()
        assert {event for event in log if event[0] == "hook"} == {
            ("hook", "a"), ("hook", "b"),
        }

    def test_failed_disabled_return_blocks_hooks_and_poisons_gate(self):
        trainer = FakeOuterTrainer([])
        controller = _controller(trainer, BoundaryPlan())
        lend = _lend()
        controller.scheduler.active_lends.append(lend)
        controller.scheduler.disabled = True
        controller.executor.return_ = lambda *a, **k: False
        with pytest.raises(RuntimeError, match="reported failure"):
            _run_boundary(controller, trainer)
        assert not any(e[0] == "hook" for e in trainer.log)
        with pytest.raises(RuntimeError, match="gate failed"):
            _run_boundary(controller, trainer)
        trainer.close()


class TestImmediateRebalance:
    @pytest.mark.parametrize("action", ["early_return", "return", "borrow"])
    def test_multiple_pairs_execute_only_one_action(self, action):
        trainer = FakeOuterTrainer([])
        lends = [_lend(lend_id=1, home="a", donor="b"),
                 _lend(lend_id=2, home="b", donor="c")]
        borrows = [BorrowPlan(home_policy="a", donor="b", home_replicas=[object()]),
                   BorrowPlan(home_policy="b", donor="c", home_replicas=[object()])]
        controller = _controller(trainer, BoundaryPlan(
            returns=lends if action == "return" else [], borrows=borrows,
        ))
        if action == "early_return":
            controller.scheduler.decide_early_returns = lambda: lends
            controller.scheduler.trace = SimpleNamespace(emit=lambda *a, **k: None)
        controller._rebalance_now()
        operations = [event for event in trainer.log if event[0] in ("return", "borrow")]
        assert len(operations) == 1
        assert operations[0][0] == ("borrow" if action == "borrow" else "return")
        if action == "early_return":
            assert controller.scheduler.decide_calls == []
        trainer.close()

    def test_fresh_metrics_can_borrow_without_waiting_for_step_end(self):
        log = []
        trainer = FakeOuterTrainer(log)
        borrow = BorrowPlan(home_policy="b", donor="a", home_replicas=[object()])
        controller = _controller(trainer, BoundaryPlan(borrows=[borrow]))

        controller._rebalance_now()
        trainer.close()

        assert ("decide", 11) in log
        assert ("borrow", "b", "a", 11) in log
        assert not any(event[0] == "hook" for event in log)

    def test_return_failure_blocks_immediate_borrow(self):
        log = []
        trainer = FakeOuterTrainer(log)
        lend = _lend()
        borrow = BorrowPlan(home_policy="b", donor="a", home_replicas=[object()])
        controller = _controller(
            trainer, BoundaryPlan(returns=[lend], borrows=[borrow]))

        controller.executor.return_ = lambda *args, **kwargs: False
        with pytest.raises(RuntimeError, match="reported failure"):
            controller._rebalance_now()
        trainer.close()

        assert not any(event[0] == "borrow" for event in log)

    def test_same_unit_transfer_only_returns_home_this_round(self):
        log = []
        trainer = FakeOuterTrainer(log)
        replica = object()
        lend = LendRecord(
            lend_id=1, home_policy="b", donor="a",
            home_replicas=[replica], guests=[object()], since_step=10,
        )
        borrow = BorrowPlan(
            home_policy="b", donor="c", home_replicas=[replica])
        controller = _controller(
            trainer, BoundaryPlan(returns=[lend], borrows=[borrow]))
        calls = []

        def return_(item, step, early=False, **kwargs):
            calls.append(("return", kwargs))
            return True

        def borrow_(item, step, **kwargs):
            calls.append(("borrow", kwargs))
            return object()

        controller.executor.return_ = return_
        controller.executor.borrow = borrow_
        controller._rebalance_now()
        trainer.close()

        assert calls == [("return", {})]



class TestEarlyReturn:
    def test_early_return_ends_round_without_ordinary_decision(self):
        log = []
        trainer = FakeOuterTrainer(log)
        lend = _lend()
        controller = _controller(trainer, BoundaryPlan())
        controller.scheduler.active_lends = [lend]
        controller.scheduler.decide_early_returns = lambda: [lend]
        controller.scheduler.trace = SimpleNamespace(emit=lambda *a, **k: None)
        def return_(item, step, early=False):
            assert early is True
            controller.scheduler.active_lends.remove(item)
            log.append(("return", item.lend_id, step, early))
            return True
        controller.executor.return_ = return_
        def decide(stats):
            assert controller.scheduler.active_lends == []
            log.append(("decide", stats.step))
            return BoundaryPlan()
        controller.scheduler.decide = decide
        assert controller.gate.run_exclusive(
            controller._rebalance_now,
        ) is True
        assert log == [("return", 1, 11, True)]
        trainer.close()

    def test_failed_early_return_prevents_ordinary_decision(self):
        trainer = FakeOuterTrainer([])
        controller = _controller(trainer, BoundaryPlan())
        controller.scheduler.decide_early_returns = lambda: [_lend()]
        controller.scheduler.trace = SimpleNamespace(emit=lambda *a, **k: None)
        controller.executor.return_ = lambda *a, **k: False
        with pytest.raises(RuntimeError, match="Early return executor reported failure"):
            controller.gate.run_exclusive(controller._rebalance_now)
        assert controller.scheduler.decide_calls == []
        assert controller.gate.failure is not None
        trainer.close()


class TestBoundaryGate:
    def test_blocking_publication_uses_same_exclusive_entry(self):
        gate = BoundaryGate()
        order = []

        assert gate.run_exclusive(
            lambda: order.append("boundary"),
            blocking=True,
        ) is True
        assert order == ["boundary"]
        assert gate.snapshot_generation() == 1

    def test_nonblocking_call_is_skipped_while_transaction_runs(self):
        gate = BoundaryGate()
        started, release = threading.Event(), threading.Event()

        def operation():
            started.set()
            assert release.wait(2)

        thread = threading.Thread(target=lambda: gate.run_exclusive(
            operation, blocking=True,
        ))
        thread.start()
        assert started.wait(2)
        assert gate.run_exclusive(lambda: None) is False
        release.set()
        thread.join(2)
        assert not thread.is_alive()

    def test_poll_loop_stops_and_joins_cleanly(self):
        seen = threading.Event()

        class Source:
            def sample_all(self):
                return {"a": SimpleNamespace()}

        class Store:
            def record_all(self, samples):
                assert set(samples) == {"a"}

        class Scheduler:
            def poll(self):
                seen.set()
                return True

        rebalanced = threading.Event()
        loop = PollLoop(
            Source(), Store(), Scheduler(), BoundaryGate(), 0.05,
            on_metrics_ready=rebalanced.set,
        )
        loop.start()
        assert seen.wait(timeout=1.0)
        assert rebalanced.wait(timeout=1.0)
        loop.stop()
        loop.join(timeout=1.0)
        assert not loop.is_alive()

    def test_stale_poll_result_is_rejected_after_boundary(self):
        gate = BoundaryGate()
        generation = gate.snapshot_generation()
        gate.run_exclusive(
            lambda: None,
            blocking=True,
        )

        committed = []
        assert gate.run_exclusive(
            lambda: committed.append(True),
            expected_generation=generation,
        ) is False
        assert committed == []


# ------------------------------------------------------------- trainer wiring
class TestTrainerWiring:
    def _real_trainer(self, config):
        from examples.multi_policy.trainer.multi_policy_trainer import MultiPolicyTrainer

        trainer = MultiPolicyTrainer.__new__(MultiPolicyTrainer)
        trainer.config = config
        trainer.trainer_mode = "separate_async"
        trainer.parameter_sync_step = 1
        trainer.train_batch_size = 4
        trainer.save_freq = -1
        trainer.total_training_steps = 1
        trainer.policy_configs = {}
        trainer.policy_trainers = {}
        trainer.replay_buffer = None
        trainer.timing_raw = {}
        trainer.agent_loop_manager = None
        trainer.global_steps = 3
        trainer._policy_pool = ThreadPoolExecutor(max_workers=2)
        trainer._dynamic_inference = None
        return trainer

    def _config(self, enabled):
        return SimpleNamespace(
            trainer=SimpleNamespace(save_freq=-1, total_training_steps=1,
                                    v1=SimpleNamespace(trainer_mode="separate_async")),
            get=lambda key, default=None: (
                {"enable": True} if enabled else default
            ),
        )

    def test_disabled_config_leaves_controller_none(self):
        trainer = self._real_trainer(self._config(enabled=False))
        trainer._init_dynamic_inference(None)
        assert trainer._dynamic_inference is None

    def test_prepare_injects_graph_derived_home_slots(self, monkeypatch):
        from examples.multi_policy.dynamic_inference import patch as dynamic_patch
        from examples.multi_policy.dynamic_inference.controller import DynamicInferenceController

        applied = []
        monkeypatch.setattr(dynamic_patch, "apply_patch", lambda: applied.append(True))
        config = {
            "dynamic_inference_scheduling": {
                "enable": True,
                "borrowing": {"pairs": []},
            },
        }
        trainer = self._real_trainer(config)
        trainer.policy_configs = {
            name: SimpleNamespace(
                actor_rollout_ref=SimpleNamespace(rollout={"custom": {}}),
            )
            for name in ("a", "b", "c")
        }

        controller = DynamicInferenceController.maybe_create(trainer)
        assert controller is not None
        controller.prepare_runtime_layout()

        assert applied == [True]
        assert {
            name: cfg.actor_rollout_ref.rollout["custom"]["dynamic_inference_max_colocate_count"]
            for name, cfg in trainer.policy_configs.items()
        } == {"a": 3, "b": 3, "c": 3}

    def test_enabled_config_builds_and_setups_controller(self, monkeypatch):
        events = []

        class FakeController:
            def __init__(self, config, trainer):
                events.append(("create", config.enable))

            @classmethod
            def maybe_create(cls, trainer):
                config = parse_scheduling_config(
                    trainer.config.get("dynamic_inference_scheduling"))
                if config is None:
                    return None
                return cls(config, trainer)

            def setup(self):
                events.append(("setup",))

            def prepare_runtime_layout(self):
                events.append(("prepare_runtime_layout",))

            def run_boundary(self, trainer):
                events.append(("run_boundary", trainer.global_steps))

            def shutdown(self):
                events.append(("shutdown",))

        import examples.multi_policy.dynamic_inference.controller as controller_mod

        monkeypatch.setattr(controller_mod, "DynamicInferenceController", FakeController)

        trainer = self._real_trainer(self._config(enabled=True))
        trainer.policy_trainers = {
            "a": SimpleNamespace(
                init_training_runtime=lambda: events.append(("init_training_runtime",)),
                init_standalone_rollout_runtime=lambda: events.append(
                    ("init_standalone_rollout_runtime",)
                ),
                on_init_end=lambda: events.append(("on_init_end",)),
            ),
        }
        trainer._validate_stage_resources = lambda stage: events.append(("validate_resources", stage))
        trainer._get_stage_resource_requests = lambda stage: [("a", "standalone_rollout", 2)]
        trainer._get_rollout_init_waves = lambda: [(2, ["a"])]
        trainer._build_dataloader = lambda: events.append(("build_dataloader",))
        trainer._build_replay_buffer = lambda: events.append(("build_replay_buffer",))
        trainer._load_checkpoint = lambda: events.append(("load_checkpoint",))

        trainer.init()

        assert trainer._dynamic_inference is not None
        assert events[:11] == [
            ("create", True),
            ("prepare_runtime_layout",),
            ("validate_resources", "training"),
            ("init_training_runtime",),
            ("build_dataloader",),
            ("build_replay_buffer",),
            ("load_checkpoint",),
            ("validate_resources", "rollout"),
            ("init_standalone_rollout_runtime",),
            ("setup",),
            ("on_init_end",),
        ]

        # on_step_end delegates to the controller instead of the plain fan-out
        hooked = []
        trainer.policy_trainers = {
            "a": SimpleNamespace(on_step_end=lambda: hooked.append("a")),
            "b": SimpleNamespace(on_step_end=lambda: hooked.append("b")),
        }
        trainer.on_step_end()
        assert hooked == []  # hooks run inside the controller, not directly
        assert ("run_boundary", 3) in events

        # shutdown releases the controller and clears the reference
        trainer._shutdown_dynamic_inference()
        assert ("shutdown",) in events
        assert trainer._dynamic_inference is None

    def test_feature_off_runs_original_on_step_end_path(self):
        trainer = self._real_trainer(self._config(enabled=False))
        hooked = []
        trainer.policy_trainers = {
            "a": SimpleNamespace(on_step_end=lambda: hooked.append("a")),
            "b": SimpleNamespace(on_step_end=lambda: hooked.append("b")),
        }
        trainer.on_step_end()
        assert sorted(hooked) == ["a", "b"]
        trainer._policy_pool.shutdown(wait=True)

    def test_shutdown_isolated_from_cleanup_failures(self):
        trainer = self._real_trainer(self._config(enabled=True))

        class ExplodingController:
            def shutdown(self):
                raise RuntimeError("boom")

        trainer._dynamic_inference = ExplodingController()
        trainer.policy_trainers = {}
        trainer._shutdown_dynamic_inference()  # must not raise
        assert trainer._dynamic_inference is None


def test_boundary_waits_for_entire_physical_operation():
    gate = BoundaryGate()
    started, release, reached = threading.Event(), threading.Event(), threading.Event()

    def operation():
        started.set()
        assert release.wait(2)

    poll = threading.Thread(target=lambda: gate.run_exclusive(operation))
    main = threading.Thread(target=lambda: gate.run_exclusive(
        reached.set,
        blocking=True,
    ))
    poll.start()
    assert started.wait(2)
    main.start()
    assert not reached.wait(0.05)
    release.set()
    poll.join(2)
    main.join(2)
    assert reached.is_set()


def test_remote_timeout_poison_survives_local_return():
    gate = BoundaryGate()

    def operation():
        raise TimeoutError('remote completion unknown')

    with pytest.raises(TimeoutError):
        gate.run_exclusive(operation)
    with pytest.raises(RuntimeError, match='gate failed'):
        gate.run_exclusive(
            lambda: pytest.fail('must not enter weight sync'),
            blocking=True,
        )
