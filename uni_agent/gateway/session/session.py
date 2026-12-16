"""Per-session gateway state, generation envelope, and lifecycle handling."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

import numpy as np
from fastapi import HTTPException

from uni_agent.gateway.session.codec import MessageCodec
from uni_agent.gateway.session.topk import (
    align_response_topk,
    extract_assistant_topk,
    requested_topk_log_probs,
    slice_response_topk,
)
from uni_agent.gateway.session.types import (
    AgentContext,
    InternalGenerationRequest,
    SessionHandle,
    Trajectory,
    UnsupportedMediaError,
)
from uni_agent.tracing import GenerationTracer, rl_insight_generation_tracer, start_generation_trace

_EMPTY_PREFIX_HASH = hashlib.sha256(b"uni-agent-prefix-v1\0empty").hexdigest()
logger = logging.getLogger(__name__)
_TRAJECTORY_CAPACITY_HINT = (
    "The trajectory limit is prompt_length + response_length. "
    "For this event, Claude Code's output-token-limit error is misleading: increasing "
    "CLAUDE_CODE_MAX_OUTPUT_TOKENS alone will not help. Check the rollout prompt_length/response_length "
    "budget or compact context earlier; the episode may be unfinished."
)


def _trim_generation_spans(
    spans: list[tuple[int, int]],
    response_len: int,
) -> list[tuple[int, int]]:
    """Keep generation spans inside a surviving response prefix.

    Spans that start past the retained prefix are dropped; a span crossing the
    cutoff is clipped. Zero-width tombstones use their start offset as the
    position and survive only while that position is inside the prefix.
    """
    kept: list[tuple[int, int]] = []
    for start, end in spans:
        if start == end:
            # Keep rollback tombstones at or before the surviving prefix. A
            # tombstone at the old end is still a valid zero-width marker.
            if start <= response_len:
                kept.append((start, end))
            continue
        if start >= response_len:
            continue
        kept.append((start, min(end, response_len)))
    return kept


class SessionPhase(str, Enum):
    """Lifecycle state for a gateway session.

    Attributes:
        ACTIVE: The session can accept generation requests.
        FINALIZED: Final trajectories were returned and the session is closed.
        ABORTED: The session was cancelled and should not produce trajectories.
    """

    ACTIVE = "ACTIVE"
    FINALIZED = "FINALIZED"
    ABORTED = "ABORTED"


@dataclass
class TrajectoryBuffer:
    """Mutable token buffer for the active trajectory under construction.

    Attributes:
        prompt_ids: Prompt token IDs for the current trajectory.
        response_ids: Accumulated response-side token IDs.
        response_mask: Labels aligned with ``response_ids``; ``1`` for model
            output and ``0`` for continuation context tokens.
        response_logprobs: Log probabilities aligned with ``response_ids`` when
            present; continuation context tokens use ``0.0``.
        routed_experts: Per-token expert-routing tensor spanning ``prompt +
            response``. Earlier rows are preserved across turns because their
            rollout logprobs were recorded under those routes; later backend
            snapshots contribute only newly covered rows.
        generation_versions: One ``(min_global_steps, max_global_steps)`` mark
            per generation, in generation order. Rollback drops the last mark
            with the tokens it describes, so a dropped assistant no longer
            widens the trajectory's version span. Marks carry ``None`` when the
            backend reports no version.
    """

    prompt_ids: list[int]
    response_ids: list[int] = field(default_factory=list)
    response_mask: list[int] = field(default_factory=list)
    generation_spans: list[tuple[int, int]] = field(default_factory=list)
    response_logprobs: list[float] = field(default_factory=list)
    response_topk_ids: Any | None = None
    response_topk_log_probs: Any | None = None
    response_support_complete: Any | None = None
    routed_experts: Any | None = None
    generation_versions: list[tuple[int | None, int | None]] = field(default_factory=list)


@dataclass
class LastAssistantStart:
    """Stable chain lengths captured immediately before its latest assistant."""

    response_ids_len: int
    routed_experts_len: int
    message_history_len: int
    image_data_len: int
    video_data_len: int
    tip_hash: str


@dataclass
class ChainState:
    """One active linear trajectory chain in a gateway session."""

    chain_id: int
    message_history: list[dict[str, Any]]
    message_tip_hash: str
    active_tool_schemas: list[dict[str, Any]] | None
    buffer: TrajectoryBuffer
    image_data: list[Any] | None
    video_data: list[Any] | None
    last_assistant_start: LastAssistantStart
    updated_seq: int
    agent_context: AgentContext | None = None
    num_coalesced_requests: int = 0
    rollback_count: int = 0
    rollback_dropped_trainable_tokens_total: int = 0
    pending_tool_call_ids: tuple[str, ...] = ()
    awaiting_external_followup_since: float | None = None


@dataclass
class InflightRequest:
    """Owner result and waiters to attribute when its generation commits."""

    future: asyncio.Future[tuple[bool, Any, int | None, int | None]]
    waiter_count: int = 0


@dataclass
class MaterializedChain:
    """A closed chain plus the ordering metadata needed at finalize."""

    trajectory: Trajectory
    order_seq: int


@dataclass
class EncodedData:
    """Session-private data prepared before backend generation.

    The session uses this as the handoff between input preparation, backend
    generation, and the commit step. It is not an actor/runtime API.

    Attributes:
        buffer: Working trajectory buffer that becomes active only after commit.
        context_ids: Token IDs sent to the inference backend.
        sampling_params: Sampling params after request merge and budget clamp.
        messages: Normalized request messages snapshotted for commit.
        tools: Tool schemas used for both encoding and response decoding.
        image_data: Image inputs carried into backend generation and trajectory
            materialization.
        video_data: Video inputs carried into backend generation and trajectory
            materialization.
        mm_processor_kwargs: Processor kwargs shared by prompt encoding and
            backend multimodal preprocessing.
        capacity_exhausted: Whether preparation determined that no generation
            can fit within the total trajectory capacity.
        chain_id: Selected active chain id, or ``None`` when commit should append
            a new chain.
        incoming_message_prefix_hashes: Stable prefix hashes for the normalized
            request history.
        last_assistant_start: Lengths immediately before this generation's
            assistant output is appended.
        rollback_applied: Whether prepare removed the selected chain's latest
            assistant before re-encoding the incoming suffix.
        rollback_dropped_trainable_tokens: Number of mask=1 tokens removed by
            that rollback.
    """

    buffer: TrajectoryBuffer
    context_ids: list[int]
    sampling_params: dict[str, Any]
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None
    image_data: list[Any] | None
    video_data: list[Any] | None
    mm_processor_kwargs: dict[str, Any]
    capacity_exhausted: bool
    chain_id: int | None
    agent_context: AgentContext | None = None
    incoming_message_prefix_hashes: list[str] = field(default_factory=list)
    last_assistant_start: LastAssistantStart | None = None
    rollback_applied: bool = False
    rollback_dropped_trainable_tokens: int = 0


@dataclass
class GenerationOutcome:
    """Business result returned by ``GatewaySession.run_generation``.

    The session emits this instead of an HTTP response dict. ``_GatewayActor``
    passes it to the provider adapter for wire response serialization.

    Attributes:
        assistant_msg: Decoded assistant message, or an empty assistant message
            for length-exhausted early returns.
        finish_reason: Finish reason returned to the actor for serialization.
        prompt_tokens: Number of context tokens sent to the backend.
        completion_tokens: Number of generated response tokens.
    """

    assistant_msg: dict[str, Any]
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int


def _merge_routed_experts(previous: Any | None, latest: Any) -> Any:
    """Preserve recorded route rows and append newly covered positions."""
    if previous is None or len(previous) == 0:
        return latest
    prefix_length = len(previous)
    if prefix_length >= len(latest):
        return previous
    return np.concatenate((previous, latest[prefix_length:]), axis=0)


class GatewaySession:
    """Behavior-bearing state container for one gateway session.

    ``_GatewayActor`` owns instances of this class, calls ``run_generation`` for
    chat requests, and delegates lifecycle operations here. The session owns the
    conversation state and trajectory materialization, while the actor owns
    HTTP routing and provider response serialization.
    """

    #: Whether the session implements the activity reporting contract.
    supports_agent_activity: bool = True

    def __init__(
        self,
        handle: SessionHandle,
        codec: MessageCodec,
        *,
        prompt_length: int | None = None,
        response_length: int | None = None,
        sampling_params: dict[str, Any] | None = None,
        enable_last_assistant_rollback: bool = True,
        coalesce_reserved_exact_requests: bool = True,
        pass_through_message_history: bool = False,
        metadata: dict[str, Any] | None = None,
        generation_tracer: GenerationTracer | None = None,
    ):
        """Create an active session bound to a handle and model codec."""
        if prompt_length is not None and prompt_length <= 0:
            raise ValueError(f"prompt_length must be positive when set, got {prompt_length}")
        if response_length is not None and response_length <= 0:
            raise ValueError(f"response_length must be positive when set, got {response_length}")

        self.handle = handle
        self._codec = codec
        # Provider adapters merge these trusted defaults before calling the
        # session; the total trajectory capacity is enforced during preparation.
        self._trajectory_capacity = (
            prompt_length + response_length if prompt_length is not None and response_length is not None else None
        )
        self._sampling_params = dict(sampling_params or {})
        self._enable_last_assistant_rollback = enable_last_assistant_rollback
        self._coalesce_reserved_exact_requests = coalesce_reserved_exact_requests
        if type(pass_through_message_history) is not bool:
            raise ValueError(
                f"pass_through_message_history must be a bool, got {type(pass_through_message_history).__name__}"
            )
        # Opt-in copy of the chat text so a custom select function can read it.
        self._pass_through_message_history = pass_through_message_history
        self._metadata = dict(metadata or {})
        self._trace_identity = dict(self._metadata.get("_trace_identity") or {})
        self._generation_tracer = generation_tracer or rl_insight_generation_tracer
        self.active_chains: list[ChainState] = []
        self.materialized_chains: list[MaterializedChain] = []
        self.reserved_chain_ids: set[int] = set()
        self._inflight_exact_requests: dict[str, InflightRequest] = {}
        self._next_chain_id = 1
        self._order_seq = 0
        self._rollback_count = 0
        self._rollback_dropped_trainable_tokens_total = 0
        self._coalesced_request_count = 0
        self._in_flight_requests = 0
        self._agent_finished = False
        self.phase = SessionPhase.ACTIVE
        self.created_at = time.time()
        self.updated_at = self.created_at
        self.request_lock = asyncio.Lock()

    @property
    def sampling_params(self) -> dict[str, Any]:
        """Return a copy of the trusted per-session sampling defaults."""
        return dict(self._sampling_params)

    async def run_generation(self, request: InternalGenerationRequest, backend) -> GenerationOutcome:
        """Run one provider-normalized generation request and return its business outcome.

        The backend is passed in for this call only; the session does not own the
        backend lifecycle. The actor/provider adapter has already lowered the
        wire payload to the internal canonical request; session never sees raw
        wire payloads. Protocol capability checks happen in the actor before
        this method, while backend errors are converted into HTTP exceptions
        here.
        """
        # Same-session requests overlap backend generation and commit in backend
        # completion order. That order also determines which trajectory an optional
        # RewardLoopWorker treats as the session's final scoring input.
        if "agent_context" in request:
            request = {**request, "agent_context": request["agent_context"].copy()}
        reserved_chain_id: int | None = None
        request_fingerprint = (
            self._compute_request_fingerprint(request) if self._coalesce_reserved_exact_requests else None
        )
        owner_request: InflightRequest | None = None
        joined_request: InflightRequest | None = None
        encoded: EncodedData | None = None
        request_started = False
        generation_span = start_generation_trace(self._generation_tracer, self._trace_identity, request)
        try:
            async with self.request_lock:
                if self.phase != SessionPhase.ACTIVE:
                    raise HTTPException(
                        status_code=409,
                        detail=f"Session {self.handle.session_id} is {self.phase.value.lower()}",
                    )
                self._in_flight_requests += 1
                request_started = True
                # Prepare can touch codec and multimodal extractor state, so only
                # backend generation runs outside the session lock.
                if request_fingerprint is not None:
                    joined_request = self._inflight_exact_requests.get(request_fingerprint)
                    if joined_request is not None:
                        joined_request.waiter_count += 1
                if joined_request is None:
                    encoded = await self._prepare_generation_inputs(request)
                    if encoded.capacity_exhausted:
                        logger.warning(
                            "Trajectory capacity prevents generation (max_trajectory_length): "
                            "session=%s chain_id=%s trajectory_capacity=%s requested_max_tokens=%s "
                            "effective_max_tokens=0 completion_tokens=0 backend_called=false. %s",
                            self.handle.session_id,
                            encoded.chain_id,
                            self._trajectory_capacity,
                            request["sampling_params"].get("max_tokens"),
                            _TRAJECTORY_CAPACITY_HINT,
                        )
                        empty_msg = {"role": "assistant", "content": ""}
                        if encoded.chain_id is not None:
                            self._close_length_exhausted_chain(encoded)
                        self._touch()
                        generation_span.capacity_exhausted(
                            prompt_tokens=len(encoded.context_ids),
                            chain_id=encoded.chain_id,
                        )
                        return GenerationOutcome(
                            assistant_msg=empty_msg,
                            finish_reason="length",
                            prompt_tokens=len(encoded.context_ids),
                            completion_tokens=0,
                        )
                    if encoded.chain_id is not None:
                        self.reserved_chain_ids.add(encoded.chain_id)
                        reserved_chain_id = encoded.chain_id
                    # Request ownership also covers first turns and new chains,
                    # which have no existing chain to reserve.
                    if request_fingerprint is not None:
                        owner_request = InflightRequest(asyncio.get_running_loop().create_future())
                        self._inflight_exact_requests[request_fingerprint] = owner_request

            if joined_request is not None:
                self._coalesced_request_count += 1
                if self._coalesced_request_count == 1:
                    logger.warning(
                        "Exact in-flight request coalesced: session=%s fingerprint=%s role=waiter. "
                        "The waiter shares the owner's backend generation and trajectory result. "
                        "Set coalesce_reserved_exact_requests=false to preserve independent "
                        "same-session sampling.",
                        self.handle.session_id,
                        request_fingerprint[:12],
                    )
                succeeded, value, chain_id, turn = await asyncio.shield(joined_request.future)
                if not succeeded:
                    raise value
                outcome = value
                generation_span.success(
                    prompt_tokens=outcome.prompt_tokens,
                    completion_tokens=outcome.completion_tokens,
                    chain_id=chain_id,
                    turn=turn or 0,
                    assistant_msg=outcome.assistant_msg,
                    finish_reason=outcome.finish_reason,
                    coalesced=True,
                )
                return outcome

            if encoded is None:
                raise RuntimeError("generation input preparation did not produce a request")

            try:
                backend_kwargs = {}
                if encoded.agent_context is not None and getattr(backend, "supports_agent_context", False) is True:
                    backend_kwargs["agent_context"] = encoded.agent_context.copy()
                output = await backend.generate(
                    request_id=self.handle.session_id,
                    prompt_ids=encoded.context_ids,
                    sampling_params=encoded.sampling_params,
                    image_data=encoded.image_data,
                    video_data=encoded.video_data,
                    mm_processor_kwargs=encoded.mm_processor_kwargs,
                    **backend_kwargs,
                )
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e)) from e
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"{e.__class__.__name__}: {e}") from e

            response_ids = list(output.token_ids)
            assistant_logprobs = None
            if encoded.sampling_params.get("logprobs", False):
                if output.log_probs is None:
                    raise RuntimeError("backend omitted logprobs when requested")
                assistant_logprobs = list(output.log_probs)
                if len(assistant_logprobs) != len(response_ids):
                    raise RuntimeError(
                        "backend logprobs must align with token_ids: "
                        f"got {len(assistant_logprobs)} logprobs for {len(response_ids)} tokens"
                    )
            requested_topk = requested_topk_log_probs(encoded.sampling_params)
            assistant_topk_ids, assistant_topk_log_probs, assistant_support_complete = extract_assistant_topk(
                output,
                response_token_count=len(response_ids),
                requested_topk=requested_topk,
            )

            runtime_token_ids = encoded.buffer.prompt_ids + encoded.buffer.response_ids
            merge_result = self._codec.merge_assistant_tokens(
                runtime_token_ids,
                response_ids,
            )
            merged_token_ids = merge_result.token_ids
            response_mask, response_logprobs = self._codec.align_response_metadata(
                merge_result,
                encoded.buffer.response_mask,
                encoded.buffer.response_logprobs if encoded.sampling_params.get("logprobs", False) else None,
                assistant_logprobs=assistant_logprobs,
            )
            response_topk_ids, response_topk_log_probs, response_support_complete = align_response_topk(
                merge_result,
                encoded.buffer.response_mask,
                encoded.buffer.response_topk_ids,
                encoded.buffer.response_topk_log_probs,
                encoded.buffer.response_support_complete,
                requested_topk=requested_topk,
                assistant_topk_ids=assistant_topk_ids,
                assistant_topk_log_probs=assistant_topk_log_probs,
                assistant_support_complete=assistant_support_complete,
            )
            prompt_length = len(encoded.buffer.prompt_ids)
            old_response_len = len(encoded.buffer.response_ids)
            if merged_token_ids[:prompt_length] != encoded.buffer.prompt_ids:
                raise RuntimeError("Continuous Token merge modified the immutable trajectory prompt")
            encoded.buffer.response_ids = list(merged_token_ids[prompt_length:])
            encoded.buffer.response_mask = list(response_mask)
            encoded.buffer.response_logprobs = list(response_logprobs or [])
            encoded.buffer.response_topk_ids = response_topk_ids
            encoded.buffer.response_topk_log_probs = response_topk_log_probs
            encoded.buffer.response_support_complete = response_support_complete
            # Existing spans survive the CT merge junction only up to the tokens
            # the merge retained; the appended model tokens form the new span.
            surviving_response_len = max(0, old_response_len - merge_result.removed_prefix_token_count)
            new_response_len = len(encoded.buffer.response_ids)
            generation_spans = _trim_generation_spans(
                encoded.buffer.generation_spans,
                surviving_response_len,
            )
            generation_spans.append((new_response_len - merge_result.appended_token_count, new_response_len))
            encoded.buffer.generation_spans = generation_spans
            encoded.buffer.generation_versions.append(
                (
                    output.extra_fields.get("min_global_steps"),
                    output.extra_fields.get("max_global_steps"),
                )
            )
            self._assert_response_logprob_alignment(encoded.buffer)

            # Re-prefill recomputes routes for old tokens, but their rollout
            # logprobs came from earlier turns. Keep those rows and append only
            # positions not covered by the recorded prefix.
            routed_experts = getattr(output, "routed_experts", None)
            if routed_experts is not None:
                encoded.buffer.routed_experts = _merge_routed_experts(
                    encoded.buffer.routed_experts,
                    routed_experts,
                )

            async with self.request_lock:
                if self.phase != SessionPhase.ACTIVE:
                    raise HTTPException(
                        status_code=409,
                        detail=f"Session {self.handle.session_id} is {self.phase.value.lower()}",
                    )
                # Decode runs under request_lock so this session's prepare/commit and
                # decode stay serialized. It does not serialize decode across sessions,
                # which share the actor codec.
                assistant_msg, finish_reason = await self._codec.decode_response(
                    response_ids,
                    tools=encoded.tools,
                    stop_reason=output.stop_reason,
                )
                chain_id = self._commit_generation_to_chain(encoded, assistant_msg)
                if owner_request is not None and owner_request.waiter_count:
                    # Attribute at commit, even if waiters cancel or resume after finalize.
                    _, chain = self._find_active_chain(chain_id)
                    chain.num_coalesced_requests += owner_request.waiter_count
                if (
                    finish_reason == "length"
                    and self._trajectory_capacity is not None
                    and len(encoded.context_ids) + len(response_ids) >= self._trajectory_capacity
                ):
                    logger.warning(
                        "Generation reached trajectory capacity (max_trajectory_length): "
                        "session=%s chain_id=%s trajectory_capacity=%s context_tokens=%s "
                        "requested_max_tokens=%s effective_max_tokens=%s completion_tokens=%s backend_called=true. %s",
                        self.handle.session_id,
                        chain_id,
                        self._trajectory_capacity,
                        len(encoded.context_ids),
                        request["sampling_params"].get("max_tokens"),
                        encoded.sampling_params["max_tokens"],
                        len(response_ids),
                        _TRAJECTORY_CAPACITY_HINT,
                    )
                if reserved_chain_id is not None:
                    self.reserved_chain_ids.discard(reserved_chain_id)
                    reserved_chain_id = None
                self._touch()
                outcome = GenerationOutcome(
                    assistant_msg=assistant_msg,
                    finish_reason=finish_reason,
                    prompt_tokens=len(encoded.context_ids),
                    completion_tokens=len(response_ids),
                )
                if owner_request is not None and request_fingerprint is not None:
                    self._resolve_inflight_exact_request(
                        request_fingerprint,
                        owner_request,
                        (True, outcome, chain_id, self._order_seq),
                    )
                generation_span.success(
                    prompt_tokens=len(encoded.context_ids),
                    completion_tokens=len(response_ids),
                    chain_id=chain_id,
                    turn=self._order_seq,
                    assistant_msg=assistant_msg,
                    finish_reason=finish_reason,
                )
                return outcome
        except BaseException as exc:
            if owner_request is not None and reserved_chain_id is not None:
                # Release the chain before waking retry waiters so an immediate
                # follow-up can select it instead of creating a sibling.
                await asyncio.shield(self._release_chain_reservation(reserved_chain_id))
                reserved_chain_id = None
            if owner_request is not None and request_fingerprint is not None:
                self._resolve_inflight_exact_request(
                    request_fingerprint,
                    owner_request,
                    (False, exc, reserved_chain_id, None),
                )
            generation_span.failure(exc)
            raise
        finally:
            generation_span.report()
            if reserved_chain_id is not None:
                await asyncio.shield(self._release_chain_reservation(reserved_chain_id))
            if request_started:
                await asyncio.shield(self._finish_in_flight_request())

    async def finalize(self) -> list[Trajectory]:
        """Close the session and return its materialized token trajectories."""
        async with self.request_lock:
            if self.phase == SessionPhase.ABORTED:
                raise RuntimeError(f"Session {self.handle.session_id} is aborted")
            if self.phase == SessionPhase.FINALIZED:
                raise RuntimeError(f"Session {self.handle.session_id} is finalized")
            self._touch()
            self._materialize_active_chains()
            if self._coalesced_request_count or self._rollback_count:
                logger.info(
                    "Session finalized with session=%s trajectories=%s num_coalesced_requests=%s "
                    "rollback_count=%s rollback_dropped_trainable_tokens_total=%s",
                    self.handle.session_id,
                    len(self.materialized_chains),
                    self._coalesced_request_count,
                    self._rollback_count,
                    self._rollback_dropped_trainable_tokens_total,
                )
            self.reserved_chain_ids.clear()
            self.phase = SessionPhase.FINALIZED
            self._touch()
            ordered_trajectories = [
                materialized.trajectory
                for materialized in sorted(self.materialized_chains, key=lambda chain: chain.order_seq)
            ]
            return ordered_trajectories

    async def abort(self) -> None:
        """Abort the session and prevent further generation."""
        async with self.request_lock:
            if self.phase == SessionPhase.ABORTED:
                return
            if self.phase == SessionPhase.FINALIZED:
                raise RuntimeError(f"Session {self.handle.session_id} is finalized")
            self.phase = SessionPhase.ABORTED
            self.active_chains = []
            self.materialized_chains = []
            self.reserved_chain_ids.clear()
            self._touch()

    def snapshot_state(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot for actor state inspection."""
        awaiting_chains = [
            chain
            for chain in self.active_chains
            if chain.pending_tool_call_ids and chain.awaiting_external_followup_since is not None
        ]
        awaiting_since = min(
            (chain.awaiting_external_followup_since for chain in awaiting_chains),
            default=None,
        )
        now = time.time()
        idle_start = max(awaiting_since, self.updated_at) if awaiting_since is not None else None
        return {
            "session_id": self.handle.session_id,
            "phase": self.phase.value,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "num_trajectories": len(self.materialized_chains),
            "has_active_trajectory": bool(self.active_chains),
            "num_active_chains": len(self.active_chains),
            "active_chain_ids": [chain.chain_id for chain in self.active_chains],
            "active_chain_tip_hashes": {chain.chain_id: chain.message_tip_hash for chain in self.active_chains},
            "in_flight_requests": self._in_flight_requests,
            "awaiting_external_followup": bool(awaiting_chains),
            "awaiting_since": awaiting_since,
            "awaiting_external_followup_seconds": (max(0.0, now - idle_start) if idle_start is not None else None),
            "session_idle_seconds": max(0.0, now - self.updated_at),
            "agent_finished": self._agent_finished,
            "pending_tool_call_ids": sorted(
                {tool_call_id for chain in awaiting_chains for tool_call_id in chain.pending_tool_call_ids}
            ),
            "pending_tool_calls_by_chain": {
                str(chain.chain_id): list(chain.pending_tool_call_ids) for chain in awaiting_chains
            },
            "rollback_count": self._rollback_count,
            "rollback_dropped_trainable_tokens_total": self._rollback_dropped_trainable_tokens_total,
            "num_coalesced_requests": self._coalesced_request_count,
        }

    async def set_agent_finished(self, agent_finished: bool) -> None:
        """Record that the external agent finished and is now being evaluated.

        The request-idle watchdog uses this flag to avoid treating a long
        grading phase with no follow-up model request as a stalled agent.
        """
        async with self.request_lock:
            if self.phase != SessionPhase.ACTIVE:
                raise RuntimeError(f"Session {self.handle.session_id} is {self.phase.value.lower()}")
            self._agent_finished = bool(agent_finished)
            self._touch()

    async def _prepare_generation_inputs(
        self,
        request: InternalGenerationRequest,
    ) -> EncodedData:
        messages = request["messages"]
        tools = request["tools"]
        sampling_params = dict(request["sampling_params"])
        mm_processor_kwargs = self._codec.mm_processor_kwargs or {}
        incoming_message_prefix_hashes = self._extend_message_prefix_hashes([], messages)
        selection = self._select_chain(
            incoming_assistant_count=sum(message["role"] == "assistant" for message in messages),
            tools=tools,
            incoming_message_prefix_hashes=incoming_message_prefix_hashes,
            agent_context=request.get("agent_context"),
        )
        rollback_applied = False
        rollback_dropped_trainable_tokens = 0

        if selection is None:
            image_data, video_data = await self._codec.extract_multi_modal_data(messages)
            prompt_ids = self._codec.build_initial_tokens(
                messages,
                tools=tools,
                image_data=image_data,
                video_data=video_data,
            )
            buffer = TrajectoryBuffer(prompt_ids=prompt_ids)
            chain_id = None
            capacity_exhausted = self._trajectory_capacity is not None and len(prompt_ids) >= self._trajectory_capacity
        else:
            selected_chain, rollback_to_last_assistant = selection
            buffer = self._copy_trajectory_buffer(selected_chain.buffer)
            self._assert_response_logprob_alignment(buffer)
            image_data, video_data = self._copy_chain_media(selected_chain)
            chain_id = selected_chain.chain_id
            if rollback_to_last_assistant:
                last_assistant_start = selected_chain.last_assistant_start
                assert last_assistant_start.response_ids_len <= len(buffer.response_ids)
                rollback_dropped_trainable_tokens = sum(buffer.response_mask[last_assistant_start.response_ids_len :])
                # One generation appends exactly one mark, so the rewritten
                # assistant is always the last one.
                del buffer.generation_versions[-1:]

                if image_data is not None:
                    assert last_assistant_start.image_data_len <= len(image_data)
                    image_data = image_data[: last_assistant_start.image_data_len] or None
                if video_data is not None:
                    assert last_assistant_start.video_data_len <= len(video_data)
                    video_data = video_data[: last_assistant_start.video_data_len] or None

                rollback_response_len = last_assistant_start.response_ids_len
                original_span_count = len(buffer.generation_spans)
                kept_spans = _trim_generation_spans(buffer.generation_spans, rollback_response_len)
                del buffer.response_ids[rollback_response_len:]
                del buffer.response_mask[rollback_response_len:]
                del buffer.response_logprobs[rollback_response_len:]
                buffer.response_topk_ids, buffer.response_topk_log_probs, buffer.response_support_complete = (
                    slice_response_topk(
                        buffer.response_topk_ids,
                        buffer.response_topk_log_probs,
                        buffer.response_support_complete,
                        rollback_response_len,
                    )
                )

                assistant_prefix = self._codec.turn_separator + self._codec.generation_prompt
                stored_ids = buffer.prompt_ids if rollback_response_len == 0 else buffer.response_ids
                assistant_prefix_start = len(stored_ids) - len(assistant_prefix)
                if stored_ids[assistant_prefix_start:] != assistant_prefix:
                    raise ValueError("Stored trajectory does not end with the assistant prefix")
                del stored_ids[assistant_prefix_start:]
                if rollback_response_len:
                    del buffer.response_mask[assistant_prefix_start:]
                    del buffer.response_logprobs[assistant_prefix_start:]
                    buffer.response_topk_ids, buffer.response_topk_log_probs, buffer.response_support_complete = (
                        slice_response_topk(
                            buffer.response_topk_ids,
                            buffer.response_topk_log_probs,
                            buffer.response_support_complete,
                            assistant_prefix_start,
                        )
                    )
                    kept_spans = _trim_generation_spans(kept_spans, assistant_prefix_start)
                else:
                    kept_spans = []
                dropped_span_count = original_span_count - len(kept_spans)
                tombstone_offset = len(buffer.response_ids)
                buffer.generation_spans = [
                    *kept_spans,
                    *([(tombstone_offset, tombstone_offset)] * dropped_span_count),
                ]
                if buffer.routed_experts is not None:
                    routed_len = last_assistant_start.routed_experts_len
                    buffer.routed_experts = buffer.routed_experts[:routed_len] if routed_len else None
                self._assert_response_logprob_alignment(buffer)
                incremental_messages = messages[last_assistant_start.message_history_len :]
                previous_messages = messages[: last_assistant_start.message_history_len]
                rollback_applied = True
            else:
                incremental_messages = messages[len(selected_chain.message_history) :]
                previous_messages = selected_chain.message_history

            appended_images = None
            updated_messages = previous_messages + incremental_messages
            merged_token_ids = None
            merged_response_mask = None
            merged_response_logprobs = None
            merged_topk_ids = None
            merged_topk_log_probs = None
            merged_support_complete = None
            current_trajectory_length = len(buffer.prompt_ids) + len(buffer.response_ids)
            capacity_exhausted = (
                self._trajectory_capacity is not None and current_trajectory_length >= self._trajectory_capacity
            )
            if incremental_messages and not capacity_exhausted:
                self._codec.validate_incremental_media(incremental_messages)
                appended_images, appended_videos = await self._codec.extract_multi_modal_data(incremental_messages)
                if appended_videos:
                    raise UnsupportedMediaError(
                        "Continuous Token context merging does not currently support incremental video data"
                    )
                runtime_token_ids = buffer.prompt_ids + buffer.response_ids
                # The merge view covers the whole updated conversation, so the
                # images handed to Continuous Token combine resolved history
                # with newly extracted images.
                updated_images = None
                if image_data is not None or appended_images is not None:
                    updated_images = [*(image_data or []), *(appended_images or [])]
                merge_result = self._codec.merge_context_tokens(
                    previous_messages,
                    updated_messages,
                    runtime_token_ids,
                    tools=tools,
                    image_data=updated_images,
                )
                merged_token_ids = merge_result.token_ids
                merged_response_mask, merged_response_logprobs = self._codec.align_response_metadata(
                    merge_result,
                    buffer.response_mask,
                    buffer.response_logprobs if sampling_params.get("logprobs", False) else None,
                )
                merged_topk_ids, merged_topk_log_probs, merged_support_complete = align_response_topk(
                    merge_result,
                    buffer.response_mask,
                    buffer.response_topk_ids,
                    buffer.response_topk_log_probs,
                    buffer.response_support_complete,
                    requested_topk=requested_topk_log_probs(sampling_params),
                )
                capacity_exhausted = (
                    self._trajectory_capacity is not None and len(merged_token_ids) >= self._trajectory_capacity
                )
            if not capacity_exhausted and merged_token_ids is not None:
                assert merged_response_mask is not None
                if buffer.routed_experts is not None and merge_result.removed_prefix_token_count:
                    retained_token_count = len(runtime_token_ids) - merge_result.removed_prefix_token_count
                    buffer.routed_experts = buffer.routed_experts[:retained_token_count]
                prompt_length = len(buffer.prompt_ids)
                old_response_len = len(buffer.response_ids)
                if merged_token_ids[:prompt_length] != buffer.prompt_ids:
                    raise RuntimeError("Continuous Token merge modified the immutable trajectory prompt")
                buffer.response_ids = list(merged_token_ids[prompt_length:])
                buffer.response_mask = list(merged_response_mask)
                buffer.response_logprobs = list(merged_response_logprobs or [])
                buffer.response_topk_ids = merged_topk_ids
                buffer.response_topk_log_probs = merged_topk_log_probs
                buffer.response_support_complete = merged_support_complete
                surviving_response_len = max(0, old_response_len - merge_result.removed_prefix_token_count)
                buffer.generation_spans = _trim_generation_spans(buffer.generation_spans, surviving_response_len)
                self._assert_response_logprob_alignment(buffer)
                if appended_images:
                    if image_data is None:
                        image_data = []
                    image_data.extend(appended_images)

        context_ids = buffer.prompt_ids + buffer.response_ids
        if capacity_exhausted:
            return EncodedData(
                buffer=buffer,
                context_ids=context_ids,
                sampling_params={},
                messages=list(messages),
                tools=tools,
                image_data=image_data,
                video_data=video_data,
                mm_processor_kwargs=mm_processor_kwargs,
                capacity_exhausted=True,
                chain_id=chain_id,
                agent_context=request.get("agent_context"),
                incoming_message_prefix_hashes=list(incoming_message_prefix_hashes),
                rollback_applied=rollback_applied,
                rollback_dropped_trainable_tokens=rollback_dropped_trainable_tokens,
            )

        remaining_trajectory_capacity = (
            self._trajectory_capacity - len(context_ids) if self._trajectory_capacity is not None else None
        )
        if remaining_trajectory_capacity is not None:
            sampling_params["max_tokens"] = min(
                sampling_params.get("max_tokens", remaining_trajectory_capacity),
                remaining_trajectory_capacity,
            )
        last_assistant_start = self._snapshot_last_assistant_start(
            buffer=buffer,
            message_history_len=len(messages),
            image_data=image_data,
            video_data=video_data,
            tip_hash=incoming_message_prefix_hashes[-1],
        )
        return EncodedData(
            buffer=buffer,
            context_ids=context_ids,
            sampling_params=sampling_params,
            messages=list(messages),
            tools=tools,
            image_data=image_data,
            video_data=video_data,
            mm_processor_kwargs=mm_processor_kwargs,
            capacity_exhausted=False,
            chain_id=chain_id,
            agent_context=request.get("agent_context"),
            incoming_message_prefix_hashes=list(incoming_message_prefix_hashes),
            last_assistant_start=last_assistant_start,
            rollback_applied=rollback_applied,
            rollback_dropped_trainable_tokens=rollback_dropped_trainable_tokens,
        )

    def _select_chain(
        self,
        *,
        incoming_assistant_count: int,
        tools: list[dict[str, Any]] | None,
        incoming_message_prefix_hashes: list[str],
        agent_context: AgentContext | None = None,
    ) -> tuple[ChainState, bool] | None:
        ranked_candidates = []
        deepest_rollback_candidates = []
        deepest_rollback_service_value = -1
        for chain in self.active_chains:
            if chain.agent_context != agent_context:
                continue
            if chain.chain_id in self.reserved_chain_ids or chain.active_tool_schemas != tools:
                continue
            assistant_start = chain.last_assistant_start
            assistant_start_len = assistant_start.message_history_len
            # A request ending exactly at the boundary is a fresh sample from
            # the same prompt, not a rewrite of the abandoned assistant.
            if assistant_start_len >= len(incoming_message_prefix_hashes):
                continue
            if incoming_message_prefix_hashes[assistant_start_len - 1] != assistant_start.tip_hash:
                continue
            if incoming_assistant_count > sum(message["role"] == "assistant" for message in chain.message_history):
                continue
            if self._is_chain_prefix_hash_match(
                chain=chain,
                incoming_message_prefix_hashes=incoming_message_prefix_hashes,
            ):
                ranked_candidates.append((chain, len(chain.message_history), True))
                continue
            if self._enable_last_assistant_rollback:
                if assistant_start_len > deepest_rollback_service_value:
                    deepest_rollback_candidates = [chain]
                    deepest_rollback_service_value = assistant_start_len
                elif assistant_start_len == deepest_rollback_service_value:
                    deepest_rollback_candidates.append(chain)

        if len(deepest_rollback_candidates) == 1:
            rollback_chain = deepest_rollback_candidates[0]
            ranked_candidates.append((rollback_chain, deepest_rollback_service_value, False))
        elif deepest_rollback_candidates and deepest_rollback_service_value > max(
            (candidate[1] for candidate in ranked_candidates),
            default=-1,
        ):
            return None
        if not ranked_candidates:
            return None
        selected_chain, _, exact_prefix_match = max(
            ranked_candidates,
            key=lambda candidate: (
                candidate[1],
                candidate[2],
                candidate[0].updated_seq,
                candidate[0].chain_id,
            ),
        )
        return selected_chain, not exact_prefix_match

    def _is_chain_prefix_hash_match(
        self,
        *,
        chain: ChainState,
        incoming_message_prefix_hashes: list[str],
    ) -> bool:
        history_len = len(chain.message_history)
        if history_len > len(incoming_message_prefix_hashes):
            return False
        if history_len == 0:
            return True
        return chain.message_tip_hash == incoming_message_prefix_hashes[history_len - 1]

    def _extend_message_prefix_hashes(
        self,
        existing_prefix_hashes: list[str],
        new_messages: list[dict[str, Any]],
    ) -> list[str]:
        prefix_hashes = list(existing_prefix_hashes)
        previous_prefix_hash = prefix_hashes[-1] if prefix_hashes else _EMPTY_PREFIX_HASH
        for message in new_messages:
            message_hash = self._compute_message_hash(message)
            prefix_hash = hashlib.sha256(
                b"uni-agent-prefix-v1\0" + previous_prefix_hash.encode("ascii") + b"\0" + message_hash.encode("ascii")
            ).hexdigest()
            prefix_hashes.append(prefix_hash)
            previous_prefix_hash = prefix_hash
        return prefix_hashes

    def _compute_message_hash(self, message: dict[str, Any]) -> str:
        canonical = self._codec.canonicalize_message_for_prefix_comparison(message)
        canonical_json = json.dumps(
            canonical,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        return hashlib.sha256(b"uni-agent-message-v1\0" + canonical_json).hexdigest()

    def _compute_request_fingerprint(self, request: InternalGenerationRequest) -> str:
        canonical_json = json.dumps(
            request,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        return hashlib.sha256(b"uni-agent-request-v1\0" + canonical_json).hexdigest()

    def _resolve_inflight_exact_request(
        self,
        request_fingerprint: str,
        owner_request: InflightRequest,
        result: tuple[bool, Any, int | None, int | None],
    ) -> None:
        if self._inflight_exact_requests.get(request_fingerprint) is not owner_request:
            return
        self._inflight_exact_requests.pop(request_fingerprint, None)
        if not owner_request.future.done():
            owner_request.future.set_result(result)

    def _copy_trajectory_buffer(self, buffer: TrajectoryBuffer) -> TrajectoryBuffer:
        return TrajectoryBuffer(
            prompt_ids=list(buffer.prompt_ids),
            response_ids=list(buffer.response_ids),
            response_mask=list(buffer.response_mask),
            generation_spans=list(buffer.generation_spans),
            response_logprobs=list(buffer.response_logprobs),
            response_topk_ids=buffer.response_topk_ids,
            response_topk_log_probs=buffer.response_topk_log_probs,
            response_support_complete=buffer.response_support_complete,
            routed_experts=buffer.routed_experts,
            generation_versions=list(buffer.generation_versions),
        )

    def _copy_chain_media(self, chain: ChainState) -> tuple[list[Any] | None, list[Any] | None]:
        return (
            self._copy_media_list(chain.image_data),
            self._copy_media_list(chain.video_data),
        )

    def _copy_media_list(self, media: list[Any] | None) -> list[Any] | None:
        # Copy only the container; media payloads may not be deepcopyable.
        return list(media) if media is not None else None

    def _assert_response_logprob_alignment(self, buffer: TrajectoryBuffer) -> None:
        assert len(buffer.response_mask) == len(buffer.response_ids), "response_mask must be aligned with response_ids"
        assert len(buffer.response_logprobs) in {
            0,
            len(buffer.response_ids),
        }, "response_logprobs must be empty or aligned with response_ids"
        if buffer.response_topk_ids is not None or buffer.response_topk_log_probs is not None:
            assert (
                buffer.response_topk_ids is not None
                and buffer.response_topk_log_probs is not None
                and buffer.response_topk_ids.shape == buffer.response_topk_log_probs.shape
                and buffer.response_topk_ids.shape[0] == len(buffer.response_ids)
            ), "response_topk_ids and response_topk_log_probs must be aligned with response_ids"
        if buffer.response_support_complete is not None:
            assert buffer.response_topk_ids is not None and buffer.response_support_complete.shape == (
                len(buffer.response_ids),
            ), "response_support_complete must be aligned with response_ids"

    def _snapshot_last_assistant_start(
        self,
        *,
        buffer: TrajectoryBuffer,
        message_history_len: int,
        image_data: list[Any] | None,
        video_data: list[Any] | None,
        tip_hash: str,
    ) -> LastAssistantStart:
        return LastAssistantStart(
            response_ids_len=len(buffer.response_ids),
            routed_experts_len=len(buffer.routed_experts) if buffer.routed_experts is not None else 0,
            message_history_len=message_history_len,
            image_data_len=len(image_data or []),
            video_data_len=len(video_data or []),
            tip_hash=tip_hash,
        )

    def _record_rollback_stats(self, encoded: EncodedData, chain: ChainState) -> None:
        if not encoded.rollback_applied:
            return
        chain.rollback_count += 1
        chain.rollback_dropped_trainable_tokens_total += encoded.rollback_dropped_trainable_tokens
        self._rollback_count += 1
        self._rollback_dropped_trainable_tokens_total += encoded.rollback_dropped_trainable_tokens

    def _commit_generation_to_chain(self, encoded: EncodedData, assistant_msg: dict[str, Any]) -> int:
        message_history = list(encoded.messages) + [assistant_msg]
        message_prefix_hashes = self._extend_message_prefix_hashes(
            encoded.incoming_message_prefix_hashes,
            [assistant_msg],
        )
        assert len(message_prefix_hashes) == len(message_history)
        if encoded.last_assistant_start is None:
            raise RuntimeError("last assistant start is missing")
        new_pending_tool_call_ids = self._assistant_tool_call_ids(assistant_msg)
        awaiting_since = time.time() if new_pending_tool_call_ids else None
        if encoded.chain_id is None:
            order_seq = self._next_order_seq()
            chain_id = self._allocate_chain_id()
            self.active_chains.append(
                ChainState(
                    chain_id=chain_id,
                    message_history=message_history,
                    message_tip_hash=message_prefix_hashes[-1],
                    active_tool_schemas=encoded.tools,
                    buffer=encoded.buffer,
                    image_data=self._copy_media_list(encoded.image_data),
                    video_data=self._copy_media_list(encoded.video_data),
                    last_assistant_start=encoded.last_assistant_start,
                    updated_seq=order_seq,
                    agent_context=encoded.agent_context,
                    pending_tool_call_ids=new_pending_tool_call_ids,
                    awaiting_external_followup_since=awaiting_since,
                )
            )
            return chain_id

        chain_index, previous_chain = self._find_active_chain(encoded.chain_id)
        self._record_rollback_stats(encoded, previous_chain)
        order_seq = self._next_order_seq()
        self.active_chains[chain_index] = replace(
            previous_chain,
            message_history=message_history,
            message_tip_hash=message_prefix_hashes[-1],
            active_tool_schemas=encoded.tools,
            buffer=encoded.buffer,
            image_data=self._copy_media_list(encoded.image_data),
            video_data=self._copy_media_list(encoded.video_data),
            last_assistant_start=encoded.last_assistant_start,
            updated_seq=order_seq,
            pending_tool_call_ids=new_pending_tool_call_ids,
            awaiting_external_followup_since=awaiting_since,
        )
        return previous_chain.chain_id

    def _assistant_tool_call_ids(self, assistant_msg: dict[str, Any]) -> tuple[str, ...]:
        tool_calls = assistant_msg.get("tool_calls")
        if not isinstance(tool_calls, list):
            return ()
        return tuple(
            str(tool_call["id"]) for tool_call in tool_calls if isinstance(tool_call, dict) and tool_call.get("id")
        )

    def _close_length_exhausted_chain(self, encoded: EncodedData) -> None:
        if encoded.chain_id is None:
            raise RuntimeError("length-exhausted chain id is missing")
        chain_index, chain = self._find_active_chain(encoded.chain_id)
        self._record_rollback_stats(encoded, chain)
        if encoded.rollback_applied and not any(encoded.buffer.response_mask):
            # A nonempty response prefix can contain only observation tokens.
            # Check the rolled-back mask for surviving model output.
            del self.active_chains[chain_index]
            return
        chain_to_materialize = chain
        if encoded.rollback_applied:
            message_history_len = chain.last_assistant_start.message_history_len
            chain_to_materialize = replace(
                chain,
                message_history=list(encoded.messages[:message_history_len]),
                message_tip_hash=encoded.incoming_message_prefix_hashes[message_history_len - 1],
                buffer=encoded.buffer,
                image_data=self._copy_media_list(encoded.image_data),
                video_data=self._copy_media_list(encoded.video_data),
            )
        order_seq = self._next_order_seq()
        self.materialized_chains.append(
            MaterializedChain(
                trajectory=self._build_materialized_trajectory(
                    chain=chain_to_materialize,
                    extra_fields={"materialization_reason": "max_trajectory_length"},
                ),
                order_seq=order_seq,
            )
        )
        del self.active_chains[chain_index]

    def _find_active_chain(self, chain_id: int) -> tuple[int, ChainState]:
        for index, chain in enumerate(self.active_chains):
            if chain.chain_id == chain_id:
                return index, chain
        raise RuntimeError(f"active chain {chain_id} not found")

    def _allocate_chain_id(self) -> int:
        chain_id = self._next_chain_id
        self._next_chain_id += 1
        return chain_id

    async def _release_chain_reservation(self, chain_id: int) -> None:
        async with self.request_lock:
            self.reserved_chain_ids.discard(chain_id)

    async def _finish_in_flight_request(self) -> None:
        async with self.request_lock:
            self._in_flight_requests -= 1
            if self._in_flight_requests < 0:
                raise RuntimeError("in-flight request count became negative")
            self._touch()

    def _next_order_seq(self) -> int:
        self._order_seq += 1
        return self._order_seq

    def _materialize_active_chains(self) -> None:
        for chain in self.active_chains:
            self.materialized_chains.append(
                MaterializedChain(
                    trajectory=self._build_materialized_trajectory(chain=chain),
                    order_seq=chain.updated_seq,
                )
            )
        self.active_chains = []

    def _build_materialized_trajectory(
        self,
        *,
        chain: ChainState,
        extra_fields: dict[str, Any] | None = None,
    ) -> Trajectory:
        self._assert_response_logprob_alignment(chain.buffer)
        response_logprobs = None
        if chain.buffer.response_logprobs:
            response_logprobs = list(chain.buffer.response_logprobs)
        has_topk = chain.buffer.response_topk_ids is not None and len(chain.buffer.response_topk_ids) > 0
        response_topk_ids = chain.buffer.response_topk_ids.copy() if has_topk else None
        response_topk_log_probs = chain.buffer.response_topk_log_probs.copy() if has_topk else None
        response_support_complete = (
            chain.buffer.response_support_complete.copy()
            if has_topk and chain.buffer.response_support_complete is not None
            else None
        )
        # Fold the surviving marks into the trajectory-level version span the trainer
        # reads for staleness metrics. Omit the keys when no backend reported a
        # version so the framework falls back instead of tagging None.
        marks = [mark for mark in chain.buffer.generation_versions if mark[0] is not None]
        trajectory_extra_fields: dict[str, Any] = {}
        if chain.agent_context is not None:
            trajectory_extra_fields["agent_context"] = chain.agent_context.copy()
        if marks:
            trajectory_extra_fields["min_global_steps"] = min(mark[0] for mark in marks)
            trajectory_extra_fields["max_global_steps"] = max(mark[1] for mark in marks)
        if extra_fields:
            trajectory_extra_fields.update(extra_fields)
        if chain.num_coalesced_requests:
            trajectory_extra_fields["num_coalesced_requests"] = chain.num_coalesced_requests
        if chain.rollback_count:
            trajectory_extra_fields["rollback_count"] = chain.rollback_count
            trajectory_extra_fields["rollback_dropped_trainable_tokens_total"] = (
                chain.rollback_dropped_trainable_tokens_total
            )
        mm_processor_kwargs = self._codec.mm_processor_kwargs
        if mm_processor_kwargs:
            trajectory_extra_fields["mm_processor_kwargs"] = mm_processor_kwargs
        # Both materialization paths are built here (finalize and the mid-generation
        # length-exhausted close), so hanging the copy here keeps them consistent.
        # The message dicts are shared, not deep-copied: treat them as read-only.
        if self._pass_through_message_history:
            trajectory_extra_fields["message_history"] = list(chain.message_history)
        return Trajectory(
            prompt_ids=list(chain.buffer.prompt_ids),
            response_ids=list(chain.buffer.response_ids),
            response_mask=list(chain.buffer.response_mask),
            response_logprobs=response_logprobs,
            generation_spans=list(chain.buffer.generation_spans),
            num_turns=self._count_chat_turns(chain.message_history),
            chain_id=chain.chain_id,
            routed_experts=chain.buffer.routed_experts,
            multi_modal_data=self._build_multi_modal_trajectory_data(
                chain.image_data,
                chain.video_data,
            ),
            extra_fields=trajectory_extra_fields,
            response_topk_ids=response_topk_ids,
            response_topk_log_probs=response_topk_log_probs,
            response_support_complete=response_support_complete,
        )

    def _count_chat_turns(self, message_history: list[dict[str, Any]]) -> int:
        return sum(1 for m in message_history if m.get("role") in ("user", "assistant")) + 1

    def _build_multi_modal_trajectory_data(
        self,
        image_data: list[Any] | None,
        video_data: list[Any] | None,
    ) -> dict[str, Any] | None:
        multi_modal_data: dict[str, Any] = {}
        if image_data:
            multi_modal_data["images"] = list(image_data)
        if video_data:
            multi_modal_data["videos"] = list(video_data)
        return multi_modal_data or None

    def _touch(self) -> None:
        self.updated_at = time.time()
