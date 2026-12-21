"""Three real gateway calls per episode with synthetic, slot-based smoke-test rewards."""

import re

import httpx

from uni_agent.tasks import TaskResult


async def run_toy(*, session, raw_prompt, model_name, successes, **_):
    # The framework assigns the same zero-based rollout slots to parents and replays.
    # Never put this index or the target reward into the model's message history.
    match = re.fullmatch(r"session-sample-\d+-rollout-(\d+)-[0-9a-f]+", session.session_id)
    if not match or not session.base_url:
        raise ValueError("Toy requires a Uni-Agent gateway rollout session")
    slot = int(match[1])
    messages = list(raw_prompt)
    async with httpx.AsyncClient(timeout=180, trust_env=False) as client:
        for turn in range(3):
            response = await client.post(
                f"{session.base_url.rstrip('/')}/chat/completions",
                json={"model": model_name, "messages": messages, "max_tokens": 128},
            )
            response.raise_for_status()
            choice = response.json()["choices"][0]
            if choice["finish_reason"] != "stop":
                raise RuntimeError(f"Toy turn {turn + 1} ended with {choice['finish_reason']}")
            if turn < 2:
                # Echo the exact assistant message. The simulated terminal never includes
                # a clock, random tool ID or sandbox path that could invalidate replay.
                messages.append(choice["message"])
                observation = ("File opened. Reply only READ.", "File checked. Reply only DONE.")[turn]
                messages.append({"role": "user", "content": observation})

    return TaskResult(reward=float(slot < successes), finished=True)
