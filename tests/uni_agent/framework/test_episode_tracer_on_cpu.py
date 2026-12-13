"""Pluggable episode tracer: lifecycle, carrier propagation and isolation; CPU-only."""

from __future__ import annotations

import asyncio

import pytest

from tests.uni_agent.framework.support import (
    _async_noop_runner,
    _build_framework_with_agent_runners,
    _FakeGatewayManager,
    _inline_runner_config,
    _trajectory,
)
from uni_agent.framework.framework import GatewayAgentFramework
from uni_agent.tasks import TaskResult
from uni_agent.tracing import _RLInsightEpisodeTrace, rl_insight_episode_tracer

CARRIER = {"traceparent": "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"}
EPISODES: list[RecordingEpisode] = []
NOT_CALLABLE = 42


class _Tracer:
    def __call__(self, **kwargs):
        return start_episode(**kwargs)


#: Callable, but an instance: it could carry unpicklable exporter state.
CALLABLE_INSTANCE = _Tracer()


class RecordingEpisode:
    def __init__(self, start, fail_on=()):
        self.start = start
        self.fail_on = set(fail_on)
        self.finishes = []

    @property
    def identity(self):
        if "identity" in self.fail_on:
            raise RuntimeError("identity boom")
        return {**CARRIER, "session_id": self.start["session_id"]}

    def finish(self, **kwargs):
        self.finishes.append(kwargs)
        if "finish" in self.fail_on:
            raise RuntimeError("finish boom")


def start_episode(**kwargs):
    EPISODES.append(RecordingEpisode(kwargs))
    return EPISODES[-1]


def start_episode_failing_identity(**kwargs):
    EPISODES.append(RecordingEpisode(kwargs, fail_on=("identity",)))
    return EPISODES[-1]


def start_episode_failing_finish(**kwargs):
    EPISODES.append(RecordingEpisode(kwargs, fail_on=("finish",)))
    return EPISODES[-1]


def start_episode_failing(**kwargs):
    raise RuntimeError("start boom")


def start_episode_cancelling(**kwargs):
    raise asyncio.CancelledError


class CancellingFinishEpisode(RecordingEpisode):
    def finish(self, **kwargs):
        self.finishes.append(kwargs)
        raise asyncio.CancelledError


def start_episode_cancelling_finish(**kwargs):
    EPISODES.append(CancellingFinishEpisode(kwargs))
    return EPISODES[-1]


def raising_postprocessor(trajectories, *, task_result):
    raise RuntimeError("postprocess boom")


async def _framework(runner, *, tracer="start_episode", finalized=None, trajectory_selection=None, **kwargs):
    EPISODES.clear()
    gateway = _FakeGatewayManager({"session-sample-0-rollout-0": finalized or [_trajectory()]})
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(runner, trajectory_selection=trajectory_selection)},
        gateway_manager=gateway,
        tracing={"episode_tracer": f"{__name__}.{tracer}"},
        **kwargs,
    )
    return framework, gateway


async def _episode(framework):
    return await framework._run_agent_episode(
        sample_fields={"raw_prompt": [], "uid": "uid-0", "tools_kwargs": {"tool": 0}},
        sample_index=0,
        session_index=0,
        global_steps=7,
        runner_name="runner",
        runner_config=framework.runner_registry["runner"],
        sampling_params={},
    )


def _rewarding_runner(calls):
    async def runner(*, tools_kwargs, **kwargs):
        calls.append(tools_kwargs)
        return TaskResult(reward=0.75, finished=True)

    return runner


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_episode_trace_spans_session_creation_to_scoring():
    runner_calls = []
    framework, gateway = await _framework(
        _rewarding_runner(runner_calls),
        finalized=[_trajectory(chain_id=1, response_ids=[1]), _trajectory(chain_id=2, response_ids=[1, 2, 3])],
        trajectory_selection="longest",
    )

    trajectories, _ = await _episode(framework)

    [episode] = EPISODES
    [session_id] = gateway.created_sessions
    assert episode.start == {
        "sample": 0,
        "session": 0,
        "uid": "uid-0",
        "global_steps": 7,
        "session_id": session_id,
        "runner_name": "runner",
    }
    identity = {**CARRIER, "session_id": session_id}
    assert gateway.created_session_kwargs[0]["metadata"]["_trace_identity"] == identity
    assert runner_calls[0]["_trace_identity"] == identity
    [finish] = episode.finishes
    assert finish["status"] == "success"
    assert finish["trajectories"] == trajectories
    assert [trajectory.reward_score for trajectory in trajectories] == [0.75]
    assert finish["reward_source"] == "agent_runner"
    assert finish["finished"] is True
    assert finish["task_result"] == TaskResult(reward=0.75, finished=True)
    assert finish["finalized_trajectory_count"] == 2


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_empty_episode_reports_finalized_count():
    framework, _ = await _framework(
        _rewarding_runner([]),
        trajectory_selection={
            "custom_select_function": {"path": "pkg://tests.uni_agent.framework.support", "name": "drop_everything"}
        },
    )

    assert await _episode(framework) == ([], {"raw_prompt": [], "uid": "uid-0", "tools_kwargs": {"tool": 0}})

    [finish] = EPISODES[0].finishes
    assert (finish["status"], finish["trajectories"], finish["finalized_trajectory_count"]) == ("empty", [], 1)


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_runner_failure_finishes_once_with_the_error():
    async def failing_runner(**kwargs):
        raise ValueError("runner boom")

    framework, gateway = await _framework(failing_runner)

    with pytest.raises(ValueError, match="runner boom") as error:
        await _episode(framework)

    assert gateway.aborted_sessions == gateway.created_sessions
    assert EPISODES[0].finishes == [
        {"runner_name": "runner", "status": "failure", "trajectories": [], "error": error.value}
    ]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_failure_after_the_runner_still_finishes_the_episode():
    framework, _ = await _framework(
        _rewarding_runner([]), trajectory_postprocessor_fqn=f"{__name__}.raising_postprocessor"
    )

    with pytest.raises(RuntimeError, match="postprocess boom") as error:
        await _episode(framework)

    assert EPISODES[0].finishes == [
        {"runner_name": "runner", "status": "failure", "trajectories": [], "error": error.value}
    ]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_cancelled_episode_finishes_as_cancelled():
    started = asyncio.Event()

    async def hanging_runner(**kwargs):
        started.set()
        await asyncio.Event().wait()

    framework, gateway = await _framework(hanging_runner)
    task = asyncio.create_task(_episode(framework))
    await started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert gateway.aborted_sessions == gateway.created_sessions
    [finish] = EPISODES[0].finishes
    assert (finish["status"], finish["trajectories"]) == ("cancelled", [])
    assert isinstance(finish["error"], asyncio.CancelledError)


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tracer,carrier",
    [
        ("start_episode_failing", {}),
        ("start_episode_cancelling", {}),
        ("start_episode_failing_identity", {}),
        ("start_episode_failing_finish", CARRIER),
        ("start_episode_cancelling_finish", CARRIER),
    ],
)
async def test_failing_episode_tracer_never_fails_an_episode(tracer, carrier, caplog):
    runner_calls = []
    framework, _ = await _framework(_rewarding_runner(runner_calls), tracer=tracer)

    trajectories, _ = await _episode(framework)

    assert [trajectory.reward_score for trajectory in trajectories] == [0.75]
    identity = runner_calls[0]["_trace_identity"]
    if carrier:
        assert CARRIER.items() <= identity.items()
    else:
        assert identity == {}
    assert "episode tracer" in caplog.text


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_rl_insight_is_the_default_episode_tracer():
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
        gateway_manager=_FakeGatewayManager({}),
    )
    assert framework._episode_tracer is rl_insight_episode_tracer


class _PreTracingFramework(GatewayAgentFramework):
    """A subclass whose explicit __init__ predates the episode_tracer option."""

    def __init__(
        self,
        gateway_manager,
        *,
        runner_registry,
        reward_loop_worker_handles=None,
        custom_reward_function_configured=False,
        processor=None,
        rollout_config=None,
        log_dir=None,
        mask_unfinished_episode=False,
        trajectory_postprocessor=None,
        trajectory_postprocessor_kwargs=None,
    ):
        super().__init__(
            gateway_manager,
            runner_registry=runner_registry,
            reward_loop_worker_handles=reward_loop_worker_handles,
            custom_reward_function_configured=custom_reward_function_configured,
            processor=processor,
            rollout_config=rollout_config,
            log_dir=log_dir,
            mask_unfinished_episode=mask_unfinished_episode,
            trajectory_postprocessor=trajectory_postprocessor,
            trajectory_postprocessor_kwargs=trajectory_postprocessor_kwargs,
        )


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_subclass_without_episode_tracer_builds_until_tracing_is_configured():
    build = {
        "agent_runners": {"runner": _inline_runner_config(_async_noop_runner)},
        "gateway_manager": _FakeGatewayManager({}),
        "framework_cls": _PreTracingFramework,
    }
    framework = await _build_framework_with_agent_runners(**build)
    assert framework._episode_tracer is rl_insight_episode_tracer

    with pytest.raises(TypeError, match="episode_tracer"):
        await _build_framework_with_agent_runners(**build, tracing={"episode_tracer": f"{__name__}.start_episode"})


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tracer,error",
    [
        (f"{__name__}.NOT_CALLABLE", TypeError),
        (f"{__name__}.CALLABLE_INSTANCE", TypeError),
        ("  ", ValueError),
        (42, ValueError),
    ],
)
async def test_invalid_episode_tracer_fails_start_up(tracer, error):
    with pytest.raises(error, match="episode tracer"):
        await _build_framework_with_agent_runners(
            agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
            gateway_manager=_FakeGatewayManager({}),
            tracing={"episode_tracer": tracer},
        )


class _StrictAgentLoopSession:
    """Mirrors rl-insight's ``_AgentLoopSession.finish`` keyword contract."""

    identity = {"session": "0"}

    def __init__(self):
        self.calls = []

    def finish(self, *, trajectories, status, runner_name=None, reward_source=None, finished=None):
        self.calls.append(
            {
                "trajectories": trajectories,
                "status": status,
                "runner_name": runner_name,
                "reward_source": reward_source,
                "finished": finished,
            }
        )


@pytest.mark.cpu
@pytest.mark.level0
def test_rl_insight_episode_trace_forwards_only_supported_fields():
    session = _StrictAgentLoopSession()
    trace = _RLInsightEpisodeTrace(session)
    trajectory = _trajectory()

    trace.finish(
        runner_name="runner",
        status="success",
        trajectories=[trajectory],
        reward_source="agent_runner",
        finished=True,
        task_result=TaskResult(),
        finalized_trajectory_count=1,
    )
    trace.finish(runner_name="runner", status="cancelled", trajectories=[], error=asyncio.CancelledError())

    assert trace.identity == {"session": "0"}
    assert session.calls == [
        {
            "trajectories": [trajectory],
            "status": "success",
            "runner_name": "runner",
            "reward_source": "agent_runner",
            "finished": True,
        },
        {"trajectories": [], "status": "cancelled", "runner_name": "runner", "reward_source": None, "finished": None},
    ]
