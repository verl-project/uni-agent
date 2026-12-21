"""Opt-in real Cline GUI and SWE-reBench verifier smoke with two scripted model turns."""

import os
from pathlib import Path

import pytest


@pytest.mark.cpu
@pytest.mark.level1
@pytest.mark.asyncio
@pytest.mark.skipif(not os.getenv("CLINE_SMOKE_PARQUET"), reason="requires Docker image mounts and SWE-reBench data")
async def test_cline_gui_edit_and_verify():
    import pyarrow.parquet as pq

    from examples.cline_swe_task.custom_reward import compute_score
    from tests.uni_agent.support import FakeTokenizer, SequencedBackend
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor
    from uni_agent.tasks import TaskConfigResolver, get_task

    batches = pq.ParquetFile(os.environ["CLINE_SMOKE_PARQUET"]).iter_batches(
        batch_size=32, columns=["data_source", "extra_info", "prompt"]
    )
    row = next(
        (
            row
            for batch in batches
            for row in batch.to_pylist()
            if row["extra_info"]["tools_kwargs"]["task"]["metadata"]["instance_id"] == "NOhs__dkey-18"
        ),
        None,
    )
    assert row is not None, "CLINE_SMOKE_PARQUET must contain the NOhs__dkey-18 fixture"
    recipe = Path(__file__).resolve().parents[3] / "examples/cline_swe_task/task_config_cline.yaml"
    backend = SequencedBackend(
        [
            "<replace_in_file>\n<path>dkey/__init__.py</path>\n<diff>\n------- SEARCH\n"
            "from ._dkey import dkey as dkey\n"
            "=======\nfrom ._dkey import dkey as dkey\nfrom pkg_resources import get_distribution\n\n"
            '__version__ = get_distribution("dkey").version\nversion_info = tuple(__version__.split("."))\n'
            "+++++++ REPLACE\n</diff>\n</replace_in_file>",
            "<attempt_completion>\n<result>Added version metadata.</result>\n</attempt_completion>",
        ]
    )
    gateway = _GatewayActor(GatewayActorConfig(tokenizer=FakeTokenizer()), backend)
    await gateway.start()
    try:
        session = await gateway.create_session("cline-smoke", sampling_params={"logprobs": True})
        config = TaskConfigResolver.from_file(str(recipe)).resolve(
            {**row["extra_info"]["tools_kwargs"]["task"], "prompt": row["prompt"]},
            runtime_model={"base_url": session.base_url, "model_name": "smoke"},
        )
        config["agent"]["run_timeout"] = 240
        result = await get_task(config).run()
        assert result.finished and result.reward == 1
        assert result.extra_info["eval_report"]["resolved"]
        score = compute_score(
            data_source=row["data_source"],
            extra_info={
                "runner_reward_info": {
                    "reward": result.reward,
                    "metrics": {"acc": result.accuracy},
                    "reward_context": result.extra_info,
                }
            },
        )
        assert score == {"score": 1.5, "acc": 1.0}
        assert len(backend.calls) == 2
        trajectories = await gateway.finalize_session(session.session_id)
        assert trajectories and all(t.response_logprobs for t in trajectories)
        assert sum(sum(t.response_mask) for t in trajectories) > 0
    finally:
        await gateway.shutdown()
