"""CPU tests. Use real framework grouping, gateway session and protocol adapters."""

import asyncio
import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException

from uni_agent.framework import framework as fw
from uni_agent.gateway.adapters.anthropic import anthropic_build_response, anthropic_to_internal
from uni_agent.gateway.adapters.openai_chat import openai_build_response, openai_to_internal
from uni_agent.gateway.gateway import _GatewayActor
from uni_agent.gateway.session import GatewaySession, SessionHandle
from uni_agent.gateway.session.prefix import PrefixSession
from uni_agent.prefix_buffer import BudgetAsyncBuffer, BudgetSyncBuffer
from uni_agent.prefix_framework import PrefixFramework
from uni_agent.prefix_sampling import Controller, Plan, PrefixSampler


class FakeCodec:
    async def extract_multi_modal_data(self, messages):
        return None, None

    mm_processor_kwargs = {}

    def build_initial_tokens(self, messages, **kwargs):
        return [100 + len(messages)]

    def validate_incremental_media(self, messages):
        pass

    def merge_context_tokens(self, before, after, ids, **kwargs):
        return NS(token_ids=ids + [102], removed_prefix_token_count=0)

    def merge_assistant_tokens(self, ids, new):
        return NS(token_ids=ids + new, removed_prefix_token_count=0)

    def align_response_metadata(self, merged, mask, probs, assistant_logprobs=None):
        return list(mask) + [int(assistant_logprobs is not None)], list(probs or []) + (assistant_logprobs or [0.0])

    def canonicalize_message_for_prefix_comparison(self, msg):
        return msg

    async def decode_response(self, ids, **kwargs):
        if ids == [11]:
            action = {"id": "a", "type": "function", "function": {"name": "read", "arguments": {}}}
            return {"role": "assistant", "content": "", "tool_calls": [action]}, "tool_calls"
        return {"role": "assistant", "content": "done"}, "stop"


class Harness:
    def __init__(self):
        # Exercise the real actor's session selection without starting Ray or HTTP.
        self.actor = _GatewayActor.__new__(_GatewayActor)
        self.actor._server_base_url = "http://localhost"
        self.actor._policy_configs = {
            "test": NS(
                use_tree_trajectory_manager=False,
                prompt_length=None,
                response_length=None,
                enable_last_assistant_rollback=True,
                coalesce_reserved_exact_requests=True,
                generation_tracer=None,
            )
        }
        self.actor._policy_codecs = {"test": FakeCodec()}
        self.actor._sessions = {}
        self.actor._session_policies = {}
        self.sessions = {}
        self.generations = 0
        self.executions = 0
        self.anthropic = False
        self.drift = False
        self.parent_k = 1
        self.child_k = 4

    async def create_session(self, session_id, sampling_params, metadata=None, **kwargs):
        handle = await self.actor.create_session(
            session_id, metadata=metadata, sampling_params=sampling_params, **kwargs
        )
        self.sessions[session_id] = self.actor._sessions[session_id]
        return handle

    async def finalize_session(self, session_id):
        return await self.actor.finalize_session(session_id)

    async def abort_session(self, session_id):
        await self.actor.abort_session(session_id)

    async def generate(self, prompt_ids, **kwargs):
        self.generations += 1
        token = 11 if prompt_ids == [101] else 22
        return NS(token_ids=[token], extra_fields={}, log_probs=[-0.1], stop_reason="stop")

    async def __call__(self, session, raw_prompt, tools_kwargs, **kwargs):
        s = self.sessions[session.session_id]
        index = int(session.session_id.split("-rollout-")[1].split("-")[0])
        lower = anthropic_to_internal if self.anthropic else openai_to_internal

        def request(messages):
            return lower(
                {"messages": messages}, base_sampling_params={"logprobs": True}, allowed_sampling_keys=frozenset()
            )

        action = await s.run_generation(request(raw_prompt), self)
        self.executions += 1
        replay = isinstance(s, PrefixSession) and s.plan is not None
        obs = "different" if replay and self.drift and index == 0 else "file"
        if self.anthropic:
            reply = anthropic_build_response(action, model="test")
            msg = {"role": "assistant", "content": reply["content"]}
            block = {"type": "tool_result", "tool_use_id": "a", "content": obs}
            feedback = {"role": "user", "content": [block]}
        else:
            msg = openai_build_response(action, model="test")["choices"][0]["message"]
            feedback = {"role": "tool", "tool_call_id": "a", "content": obs}
        await s.run_generation(request(raw_prompt + [msg, feedback]), self)
        parent_k = 0 if raw_prompt[0]["content"] == "unsolved" else self.parent_k
        return fw.TaskResult(reward=int(index < (self.child_k if replay else parent_k)), finished=True)


class TestPrefixSampling(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.h = Harness()
        self.fields = {
            "uid": "1",
            "tools_kwargs": {"task": {"name": "terminal"}},
            "raw_prompt": [{"role": "user", "content": "fix"}],
        }
        config = fw._RunnerConfig("test", {}, "inline_async", 0)
        with patch.object(fw, "_materialize_runner", return_value=self.h):
            self.agent = PrefixFramework(
                self.h,
                runner_registry={"task": config},
                rollout_config={"n": 8},
                prefix_sampling=True,
            )
        self.agent._build_session_sampling_params = lambda **kw: {}
        self.agent._write_session_trajectories_to_tq = AsyncMock()

        self.agent._extract_sample_fields = lambda prompts, sample_index: prompts[sample_index]

    async def batch(self, uid, partition="train", *, size=1, step=1, content="fix"):
        write = self.agent._write_session_trajectories_to_tq
        write.reset_mock()
        put = AsyncMock()
        prompts = [
            dict(self.fields, uid=f"{uid}-{i}", global_steps=step, raw_prompt=[{"role": "user", "content": content}])
            for i in range(size)
        ]
        before = self.h.executions
        with patch.object(fw, "tq", NS(async_kv_put=put)):
            stats = await self.agent._run_batch_rollouts(
                prompts,
                global_steps=step,
                partition_id=partition,
                num_sessions=8,
            )
        self.stats = stats
        self.assertFalse(self.h.actor._sessions)
        self.assertFalse(self.h.actor._session_policies)
        self.assertEqual(self.h.executions - before, size * 8)
        if partition != "train":
            self.assertEqual(write.await_count, size * 8)
            return
        self.assertEqual(stats["num_fresh_groups"] + stats["num_rerollout_groups"], size)
        self.assertEqual(stats["requested_sessions"], size * 8)
        self.assertEqual(stats["num_success_sessions"] + stats["num_failed_sessions"], size * 8)
        self.assertEqual(write.await_count, (size - stats["num_filtered_groups"]) * 8)
        self.assertCountEqual(
            [c.kwargs["key"] for c in put.await_args_list if c.kwargs["tag"]["status"] != "running"],
            [p["uid"] for p in prompts],
        )
        rows = [call.kwargs["trajectories"][0] for call in write.await_args_list]
        self.assertTrue(all("_ps_trace" not in t.extra_fields for t in rows))
        for call in write.await_args_list:
            self.assertEqual(call.kwargs["sample_fields"]["uid"], call.kwargs["uid"])
            self.assertEqual(call.kwargs["sample_fields"]["global_steps"], step)
            self.assertNotIn("_ps_trace", call.kwargs["sample_fields"])
            self.assertNotIn("_ps_metadata", call.kwargs["sample_fields"])
        return rows

    async def test_three_turn_toy(self):
        import json
        from functools import partial
        from pathlib import Path

        import httpx

        from uni_agent.prefix_toy import run_toy

        data = Path(__file__).resolve().parents[2] / "examples/prefix_sampling/toy.jsonl"
        prompts = [
            {"uid": str(i), "raw_prompt": json.loads(line)["prompt"]}
            for i, line in enumerate(data.read_text().splitlines())
        ]
        self.assertEqual(len(prompts), 16)
        self.agent._dispatch_size = 8
        self.agent._inline_runners["task"] = partial(run_toy, model_name="test", successes=2)
        calls = []

        async def gateway(request):
            session = self.h.sessions[request.url.path.split("/")[2]]
            body = json.loads(request.content)
            calls.append((session.plan is not None, len(body["messages"])))
            internal = openai_to_internal(
                body, base_sampling_params={"logprobs": True}, allowed_sampling_keys=frozenset({"max_tokens"})
            )
            action = await session.run_generation(internal, self.h)
            return httpx.Response(200, json=openai_build_response(action, model="test"))

        # Use the real HTTP client and protocol, replacing the transport and model only.
        client = partial(httpx.AsyncClient, transport=httpx.MockTransport(gateway))
        decode = AsyncMock(return_value=({"role": "assistant", "content": "OK"}, "stop"))
        with (
            patch.object(httpx, "AsyncClient", client),
            patch.object(FakeCodec, "decode_response", decode),
            patch.object(fw, "tq", NS(async_kv_put=AsyncMock())),
        ):
            stats = await self.agent._run_batch_rollouts(prompts, global_steps=1, partition_id="train", num_sessions=8)
        self.assertEqual(stats["num_failed_sessions"], 0)
        self.assertEqual(stats["num_rerollout_groups"], 8)
        self.assertEqual(stats["num_filtered_groups"], 0)
        self.assertEqual(self.h.generations, 64 * 3 + 64 * 2)
        self.assertCountEqual(calls, [(replay, n) for replay in (False, True) for n in (1, 3, 5)] * 64)
        groups = {}
        for call in self.agent._write_session_trajectories_to_tq.await_args_list:
            traj = call.kwargs["trajectories"][0]
            uid = int(call.kwargs["uid"])
            groups.setdefault(uid, []).append(traj.reward_score)
            self.assertEqual(sum(traj.response_mask), 3 if uid < 8 else 2)
        self.assertEqual(len(groups), 16)
        for rewards in groups.values():
            self.assertEqual(rewards, [1, 1, 0, 0, 0, 0, 0, 0])

    async def check_prefix(self):
        self.agent._dispatch_size = 1
        rows = await self.batch("first-and-only-visit", size=2)
        cold, replay = rows[:8], rows[8:]
        self.assertEqual(sum(t.reward_score for t in cold), 1)
        self.assertEqual(sum(t.reward_score for t in replay), 4)
        self.assertEqual(cold[0].response_mask, [1, 0, 1])
        self.assertEqual(self.h.executions, 16)
        self.assertEqual(self.h.generations, 24)
        for traj in replay:
            self.assertEqual(traj.prompt_ids, [103])
            self.assertEqual(traj.response_ids, [22])
            self.assertEqual(traj.response_logprobs, [-0.1])
            self.assertEqual(traj.response_mask, [1])
        self.assertEqual(self.stats["num_rerollout_groups"], 1)

    async def test_openai(self):
        await self.check_prefix()

    async def test_anthropic(self):
        self.h.anthropic = True
        await self.check_prefix()

    async def test_drift_drops_child_preserves_parent(self):
        self.h.drift = True
        with self.assertLogs(level="INFO") as logs:
            self.agent._dispatch_size = 1
            rows = await self.batch("retry", size=2)
        self.assertEqual(len(rows), 8)
        self.assertIn("prefix_sampling discard", str(logs.output))
        self.assertEqual(self.h.executions, 16)
        self.assertTrue(all(t.response_ids == [11, 102, 22] for t in rows))

    async def test_no_validation_replay(self):
        await self.batch("train")
        await self.batch("val", "val")
        self.assertIs(type(list(self.h.sessions.values())[-1]), GatewaySession)
        self.assertEqual(self.h.generations, 32)
        self.assertEqual(len(self.agent._prefix_sampler.replays), 1)

    async def test_child_uniform_updates_controller_without_publishing(self):
        self.agent._dispatch_size = 1
        self.h.child_k = 0
        await self.batch("a", size=2)
        self.assertEqual(self.stats["num_rerollout_groups"], 1)
        self.assertAlmostEqual(self.agent._prefix_sampler.controllers[1].average, 0.475)
        self.h.child_k = 8
        await self.batch("b", size=2)
        self.assertAlmostEqual(self.agent._prefix_sampler.controllers[1].average, 0.50125)

    async def test_no_recursive_child(self):
        self.h.parent_k = 7
        self.h.child_k = 2
        self.agent._dispatch_size = 1
        await self.batch("easy", size=2)
        self.assertFalse(self.agent._prefix_sampler.replays)
        self.assertEqual(self.h.executions, 16)
        self.assertAlmostEqual(self.agent._prefix_sampler.controllers[7].average, 0.4875)

    async def test_next_batch_replay_has_priority_then_deferred(self):
        await self.batch("a", content="A")
        replay = await self.batch("b", step=2, content="B")
        self.assertTrue(all(t.response_ids == [22] for t in replay))
        self.assertEqual(self.stats["num_rerollout_groups"], 1)
        write = self.agent._write_session_trajectories_to_tq
        self.assertEqual(write.await_args.kwargs["sample_fields"]["raw_prompt"][0]["content"], "A")
        await self.batch("c", step=3, content="C")
        self.assertEqual(write.await_args.kwargs["sample_fields"]["raw_prompt"][0]["content"], "B")
        self.assertEqual(self.agent._prefix_sampler.deferred[0]["raw_prompt"][0]["content"], "C")

    async def test_all_filtered_stops_without_refill(self):
        self.h.parent_k = 0
        row = dict(self.fields, global_steps=1)
        with (
            patch.object(fw, "tu", NS(get=lambda data, key, default=None: data[0].get(key, default))),
            patch.object(fw, "tq", NS(async_kv_put=AsyncMock())),
        ):
            with self.assertRaisesRegex(RuntimeError, "budget exhausted"):
                await self.agent.generate_sequences([row])
        self.assertEqual(len(self.h.sessions), 8)

    def test_mixed_fifo_budget(self):
        sampler = self.agent._prefix_sampler
        plan = Plan(1, (("obs", "action"),), "handoff")
        for i in range(12):
            sampler.replays.append((dict(self.fields, uid=str(i), task_number=i), plan))
        rows = [dict(self.fields, uid=f"b{i}", task_number=i + 12) for i in range(64)]
        jobs = sampler.assemble(rows)
        self.assertEqual([fields["uid"] for fields, _ in jobs], [row["uid"] for row in rows])
        self.assertEqual([fields["task_number"] for fields, _ in jobs], list(range(64)))
        self.assertEqual([p for _, p in jobs], [plan] * 12 + [None] * 52)
        self.assertEqual([item["task_number"] for item in sampler.deferred], list(range(64, 76)))

    async def test_budget_64x8(self):
        self.agent._dispatch_size = 32
        await self.batch("parent", size=64)
        self.assertEqual(len(self.h.sessions), 512)
        self.assertEqual(self.stats["num_rerollout_groups"], 32)
        self.assertEqual(self.stats["num_fresh_groups"], 32)
        self.agent._prefix_sampler = None
        self.h.parent_k = 8
        await self.batch("baseline", size=64)
        self.assertEqual(len(self.h.sessions), 1024)
        self.assertEqual(self.stats["num_filtered_groups"], 64)
        self.assertEqual(self.stats["num_success_outputs"], 0)

    async def test_sync_verl_mixed_batch(self):
        await self.check_verl_mixed_batch("sync")

    async def test_colocate_async_verl_mixed_batch(self):
        await self.check_verl_mixed_batch("colocate_async")

    async def test_separate_async_verl_mixed_batch(self):
        await self.check_verl_mixed_batch("separate_async")

    async def check_verl_mixed_batch(self, mode):
        """Two fresh groups and one replay spend three slots. A flat group writes no rows."""
        self.agent._trainer_mode = mode
        self.agent._dispatch_size = 2
        from verl.trainer.ppo.v1 import replay_buffer as rb

        tags = {uid: {"status": "pending", "global_steps": 1, "is_prompt": True} for uid in ("A", "B", "C")}
        rows = {}

        async def put(key, tag, partition_id):
            tags.setdefault(key, {}).update(tag)

        async def put_batch(keys, fields, tags, partition_id):
            for key, row, tag in zip(keys, fields, tags, strict=True):
                rows[key] = row
                await put(key, tag, partition_id)

        def clear(keys, partition_id):
            for key in keys:
                tags.pop(key, None)

        def read(keys, partition_id, select_fields):
            return {name: [rows[key][name] for key in keys] for name in select_fields}

        queue = NS(
            async_kv_put=put,
            async_kv_batch_put=put_batch,
            kv_list=lambda: {"train": tags},
            kv_clear=clear,
            kv_batch_get=read,
        )
        self.agent._trajectory_to_tq_field_and_tag = lambda **kw: ({"uid": kw["sample_fields"]["uid"]}, {})
        del self.agent._write_session_trajectories_to_tq
        prompts = [
            dict(self.fields, uid="A"),
            dict(self.fields, uid="B", raw_prompt=[{"role": "user", "content": "unsolved"}]),
            dict(self.fields, uid="C"),
        ]
        self.agent._extract_sample_fields = lambda prompts, sample_index: prompts[sample_index]
        with patch.object(fw, "tq", queue), patch.object(fw, "_list_of_tq_fields_to_tensordict", list):
            stats = await self.agent._run_batch_rollouts(prompts, global_steps=1, partition_id="train", num_sessions=8)
        self.assertEqual(stats["num_rerollout_groups"], 1)
        self.assertEqual(self.h.executions, 24)
        self.assertEqual(len(rows), 16)
        with patch.object(rb, "tq", queue), patch.object(rb, "KVBatchMeta", NS):
            buffer = BudgetSyncBuffer if mode == "sync" else BudgetAsyncBuffer
            sampler = buffer(
                trainer_mode=mode,
                trainer_config={},
                max_off_policy_threshold=3,
                max_off_policy_strategy="wait",
                sampler_kwargs={},
                refill_fn=lambda n: self.fail(f"unexpected refill {n}"),
            )
            self.assertIsNone(sampler.refill_fn)
            sampler._wait_for_next_poll = lambda *args: self.fail("unexpected wait for another prompt")
            batch, _ = sampler.sample(global_steps=1, partition_id="train", batch_size=3)
        self.assertEqual(len(batch.keys), 16)
        self.assertCountEqual([rows[key]["uid"] for key in batch.keys], ["A"] * 8 + ["C"] * 8)
        self.assertNotIn("B", tags)

    def test_async_does_not_refill_or_train_partial_writes(self):
        from verl.trainer.ppo.v1 import replay_buffer as rb

        sampler = BudgetAsyncBuffer(
            trainer_mode="colocate_async",
            trainer_config={},
            max_off_policy_threshold=2,
            max_off_policy_strategy="wait",
            sampler_kwargs={},
            refill_fn=lambda n: self.fail("unexpected refill"),
        )
        sampler._wait_for_next_poll = lambda *args: self.fail("unexpected poll")
        tags = {"A": {"status": "failure", "is_prompt": True, "global_steps": 1}, "A_0_0": {}}
        queue = NS(kv_list=lambda: {"train": tags}, kv_clear=lambda **kw: None)
        with patch.object(rb, "tq", queue), patch.object(rb, "KVBatchMeta", NS):
            with self.assertRaisesRegex(RuntimeError, "framework error"):
                sampler.sample(global_steps=1, partition_id="train", batch_size=1)
            tags.pop("A_0_0")
            tags["A"]["status"] = "finished"
            with self.assertRaisesRegex(RuntimeError, "budget exhausted"):
                sampler.sample(global_steps=1, partition_id="train", batch_size=1)

    def test_async_waits_for_stale_inflight_group(self):
        sampler = BudgetAsyncBuffer(
            trainer_mode="separate_async",
            trainer_config={},
            max_off_policy_threshold=2,
            max_off_policy_strategy="wait",
            sampler_kwargs={},
        )
        sampler.running_keys["train"].add("pending")
        sampler.prompt_global_steps["train"]["pending"] = 1
        self.assertTrue(sampler._has_enough_samples(1, "train", 1, {"B"}))
        self.assertFalse(sampler._has_enough_samples(2, "train", 1, {"B"}))

    async def test_overlapping_dispatches_use_distinct_prefixes(self):
        self.agent._trainer_mode = "colocate_async"
        await self.batch("initial", size=2)
        self.assertEqual(len(self.agent._prefix_sampler.replays), 2)
        with patch.object(fw, "tq", NS(async_kv_put=AsyncMock())):
            stats = await asyncio.gather(
                *(
                    self.agent._run_batch_rollouts(
                        [dict(self.fields, uid=f"next-{i}")], global_steps=i + 2, partition_id="train", num_sessions=8
                    )
                    for i in range(2)
                )
            )
        self.assertEqual([s["num_rerollout_groups"] for s in stats], [1, 1])
        self.assertFalse(self.agent._prefix_sampler.replays)
        self.assertEqual(self.h.executions, 32)

    async def test_no_child_for_balanced_or_uniform(self):
        for k in (0, 3, 4, 5, 8):
            self.h.parent_k = k
            await self.batch(str(k))
            self.assertEqual(self.stats["num_rerollout_groups"], 0)
        self.assertEqual(self.h.executions, 40)

    async def test_disabled(self):
        self.agent._prefix_sampler = None
        await self.batch("a")
        await self.batch("b")
        self.assertEqual(self.h.generations, 32)

    def test_buckets_and_one_use(self):
        for k in range(9):
            sampler = PrefixSampler()
            data = []
            for i in range(8):
                t = NS(reward_score=int(i < k), finished=True, extra_fields={}, response_mask=[1])
                data.append(([t], {}, [("a", i), ("b", None)]))
            plan = sampler.select(data, sampler.pass_count(data))
            if k in (1, 2, 6, 7):
                self.assertEqual(plan.turns[0][1] < k, k < 4)
                self.assertEqual(plan.boundary, "b")
            else:
                self.assertIsNone(plan)

    def test_controller(self):
        for hard, expected in [(True, 0.55), (False, 0.45)]:
            c = Controller()
            for _ in range(7):
                c.observe(0, hard)
            self.assertEqual(c.ratio, expected)

    async def test_no_task_metadata(self):
        self.fields["tools_kwargs"] = {}
        await self.check_prefix()

    async def test_four_sessions_per_prompt(self):
        self.agent._n = 4
        self.agent._prefix_sampler = PrefixSampler(4)
        self.agent._dispatch_size = 1
        self.h.child_k = 2
        with patch.object(fw, "tq", NS(async_kv_put=AsyncMock())):
            stats = await self.agent._run_batch_rollouts(
                [self.fields, dict(self.fields, uid="2")], global_steps=1, partition_id="train", num_sessions=4
            )
        self.assertEqual(stats["num_rerollout_groups"], 1)
        self.assertEqual(stats["requested_sessions"], 8)
        self.assertEqual(stats["num_success_outputs"], 8)
        self.assertEqual(self.h.generations, 12)
        self.assertEqual(set(self.agent._prefix_sampler.controllers), {1, 3})

    async def test_replay_mismatch_cannot_be_bypassed_by_retry(self):
        request = {"messages": self.fields["raw_prompt"], "tools": None, "sampling_params": {}}
        session = PrefixSession(SessionHandle("s"), FakeCodec(), metadata={"prefix_sampling": {"plan": None}})
        key = session._key(request)
        action = NS(assistant_msg={"content": "read"})
        session.plan = Plan(2, ((key, action), (key, action)), key)
        for _ in range(2):
            self.assertIs(await session.run_generation(request, self.h), action)
        with self.assertRaises(HTTPException):
            await session.run_generation({**request, "tools": [{"type": "changed"}]}, self.h)
        with self.assertRaises(HTTPException):
            await session.run_generation(request, self.h)
        self.assertEqual(self.h.generations, 0)
        self.assertEqual(await session.finalize(), [])

    async def test_partial_tq_write_does_not_enqueue_replay(self):
        self.agent._write_session_trajectories_to_tq.side_effect = [None, RuntimeError("write failed")]
        put = AsyncMock()
        with patch.object(fw, "tq", NS(async_kv_put=put)), self.assertRaisesRegex(RuntimeError, "write failed"):
            await self.agent._run_batch_rollouts([self.fields], global_steps=1, partition_id="train", num_sessions=8)
        self.assertEqual(put.await_args.kwargs["tag"]["status"], "failure")
        self.assertFalse(self.agent._prefix_sampler.replays)

    async def test_failed_terminal_marker_does_not_commit_prefix(self):
        put = AsyncMock(side_effect=[None, RuntimeError("terminal failed"), None])
        with patch.object(fw, "tq", NS(async_kv_put=put)), self.assertRaisesRegex(RuntimeError, "terminal failed"):
            await self.agent._run_batch_rollouts([self.fields], global_steps=1, partition_id="train", num_sessions=8)
        self.assertEqual(put.await_args.kwargs["tag"]["status"], "failure")
        self.assertFalse(self.agent._prefix_sampler.replays)

    async def test_no_prefix_on_subagent(self):
        request = {
            "messages": self.fields["raw_prompt"],
            "tools": None,
            "sampling_params": {},
            "agent_context": {"agent_id": "worker-1"},
        }
        session = PrefixSession(SessionHandle("s"), FakeCodec(), metadata={"prefix_sampling": {"plan": None}})
        await session.run_generation(request, self.h)
        (traj,) = await session.finalize()
        self.assertNotIn("_ps_trace", traj.extra_fields)

    def test_incomplete_or_ungraded_group(self):
        sampler = PrefixSampler()
        t = NS(reward_score=0, finished=True, extra_fields={}, response_mask=[1])
        passed = NS(reward_score=1, finished=True, extra_fields={}, response_mask=[1])
        sample = ([passed], {}, [("a", "ok"), ("b", None)])
        self.assertIsNone(sampler.pass_count([sample] + [([t], {}, None)] * 6))
        t.finished = False
        self.assertIsNone(sampler.pass_count([sample] + [([t], {}, None)] * 7))


if __name__ == "__main__":
    unittest.main()
