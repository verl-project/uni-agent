from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from uni_agent.framework.framework import GatewayAgentFramework


def _rollout_config():
    return SimpleNamespace(
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        calculate_log_probs=False,
        topk_log_probs=0,
        val_kwargs=SimpleNamespace(temperature=0, top_p=0.95, top_k=-1),
    )


def _framework(tokenizer):
    framework = object.__new__(GatewayAgentFramework)
    framework._rollout_config = _rollout_config()
    framework._tokenizer = tokenizer
    return framework


class _Tokenizer:
    def __init__(self, eos_token_id):
        self.eos_token_id = eos_token_id


@pytest.mark.cpu
@pytest.mark.level0
def test_session_sampling_params_include_scalar_tokenizer_eos():
    params = _framework(_Tokenizer(248046))._build_session_sampling_params(
        partition_id="train",
        sample_fields={},
    )

    assert params["stop_token_ids"] == [248046]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize("eos_token_id, expected", [([3, 1, 3], [1, 3]), ({3, 1}, [1, 3]), ((2, 2), [2])])
def test_session_sampling_params_normalize_eos_collections(eos_token_id, expected):
    params = _framework(_Tokenizer(eos_token_id))._build_session_sampling_params(
        partition_id="train",
        sample_fields={},
    )

    assert params["stop_token_ids"] == expected


@pytest.mark.cpu
@pytest.mark.level0
def test_session_sampling_params_keep_eos_for_validation_and_greedy_overrides():
    framework = _framework(_Tokenizer(248046))

    val_params = framework._build_session_sampling_params(partition_id="val", sample_fields={})
    greedy_params = framework._build_session_sampling_params(
        partition_id="train",
        sample_fields={"__do_sample__": False},
    )

    assert val_params["temperature"] == 0
    assert val_params["stop_token_ids"] == [248046]
    assert greedy_params["temperature"] == 0
    assert greedy_params["stop_token_ids"] == [248046]


@pytest.mark.cpu
@pytest.mark.level0
def test_session_sampling_params_omit_stop_ids_without_tokenizer_eos():
    for tokenizer in (None, _Tokenizer(None)):
        params = _framework(tokenizer)._build_session_sampling_params(
            partition_id="train",
            sample_fields={},
        )
        assert "stop_token_ids" not in params


@pytest.mark.cpu
@pytest.mark.level0
def test_from_config_wires_tokenizer_for_eos_stop_ids():
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "n": 1,
                    "temperature": 0.7,
                    "top_p": 0.8,
                    "top_k": 20,
                    "calculate_log_probs": True,
                    "val_kwargs": {"n": 1, "temperature": 0, "top_p": 0.95, "top_k": -1},
                    "custom": {
                        "agent_framework": {
                            "agent_runners": {
                                "runner": {"runner_fqn": "unused", "dispatch_mode": "ray_task"},
                            },
                        }
                    },
                }
            }
        }
    )
    tokenizer = _Tokenizer(248046)

    framework = GatewayAgentFramework.from_config(
        config=config,
        gateway_manager=object(),
        tokenizer=tokenizer,
    )

    assert framework._tokenizer is tokenizer
    params = framework._build_session_sampling_params(partition_id="train", sample_fields={})
    assert params["stop_token_ids"] == [248046]


class _LegacyFramework(GatewayAgentFramework):
    """A subclass whose explicit __init__ predates the tokenizer option."""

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
def test_from_config_skips_tokenizer_for_legacy_subclass():
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "n": 1,
                    "temperature": 0.7,
                    "top_p": 0.8,
                    "top_k": 20,
                    "calculate_log_probs": True,
                    "val_kwargs": {"n": 1, "temperature": 0, "top_p": 0.95, "top_k": -1},
                    "custom": {
                        "agent_framework": {
                            "agent_runners": {
                                "runner": {"runner_fqn": "unused", "dispatch_mode": "ray_task"},
                            },
                        }
                    },
                }
            }
        }
    )

    framework = _LegacyFramework.from_config(
        config=config,
        gateway_manager=object(),
        tokenizer=_Tokenizer(248046),
    )

    assert framework._tokenizer is None
    assert "stop_token_ids" not in framework._build_session_sampling_params(
        partition_id="train",
        sample_fields={},
    )
