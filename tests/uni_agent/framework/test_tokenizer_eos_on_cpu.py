from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from uni_agent.framework import entry as entry_module
from uni_agent.framework.framework import GatewayAgentFramework


def _rollout_config(**overrides):
    return SimpleNamespace(
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        calculate_log_probs=False,
        topk_log_probs=0,
        val_kwargs=SimpleNamespace(temperature=0, top_p=0.95, top_k=-1),
        **overrides,
    )


def _framework(tokenizer):
    framework = object.__new__(GatewayAgentFramework)
    framework._rollout_config = _rollout_config()
    framework._tokenizer = tokenizer
    return framework


def _config():
    return OmegaConf.create(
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


class _Tokenizer:
    def __init__(self, eos_token_id):
        self.eos_token_id = eos_token_id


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
def test_sampling_params_include_normalized_tokenizer_eos():
    for eos_token_id, expected in (([3, 1, 3], [1, 3]), ({3, 1}, [1, 3]), ((2, 2), [2]), (248046, [248046])):
        params = _framework(_Tokenizer(eos_token_id))._build_session_sampling_params(
            partition_id="train",
            sample_fields={},
        )
        assert params["stop_token_ids"] == expected

    framework = _framework(_Tokenizer(248046))
    val_params = framework._build_session_sampling_params(partition_id="val", sample_fields={})
    greedy_params = framework._build_session_sampling_params(
        partition_id="train",
        sample_fields={"__do_sample__": False},
    )
    assert val_params["temperature"] == 0 and val_params["stop_token_ids"] == [248046]
    assert greedy_params["temperature"] == 0 and greedy_params["stop_token_ids"] == [248046]

    for tokenizer in (None, _Tokenizer(None), _Tokenizer(())):
        params = _framework(tokenizer)._build_session_sampling_params(partition_id="train", sample_fields={})
        assert "stop_token_ids" not in params


@pytest.mark.cpu
@pytest.mark.level0
def test_ignore_eos_config_suppresses_default_tokenizer_stop_ids():
    tokenizer = _Tokenizer(248046)
    framework = object.__new__(GatewayAgentFramework)
    framework._tokenizer = tokenizer
    for partition_id in ("train", "val"):
        framework._rollout_config = _rollout_config(ignore_eos=True)
        params = framework._build_session_sampling_params(partition_id=partition_id, sample_fields={})
        assert "stop_token_ids" not in params

    framework._rollout_config = _rollout_config(ignore_eos=False)
    assert framework._build_session_sampling_params(partition_id="train", sample_fields={})["stop_token_ids"] == [248046]


@pytest.mark.cpu
@pytest.mark.level0
def test_from_config_wires_tokenizer_and_skips_legacy_factories(monkeypatch):
    tokenizer = _Tokenizer(248046)
    framework = GatewayAgentFramework.from_config(
        config=_config(),
        gateway_manager=object(),
        tokenizer=tokenizer,
    )
    assert framework._tokenizer is tokenizer
    assert framework._build_session_sampling_params(partition_id="train", sample_fields={})["stop_token_ids"] == [248046]

    legacy = _LegacyFramework.from_config(config=_config(), gateway_manager=object(), tokenizer=tokenizer)
    assert legacy._tokenizer is None
    assert "stop_token_ids" not in legacy._build_session_sampling_params(partition_id="train", sample_fields={})

    class _RecordingFactory(GatewayAgentFramework):
        @classmethod
        def from_config(cls, config, gateway_manager, processor=None, tokenizer=None, reward_loop_worker_handles=None):
            return "tokenizer", tokenizer

    class _LegacyFactory(GatewayAgentFramework):
        @classmethod
        def from_config(cls, config, gateway_manager, processor=None, reward_loop_worker_handles=None):
            return "legacy", processor

    monkeypatch.setattr(entry_module, "omega_conf_to_dataclass", lambda _cfg: SimpleNamespace(tokenizer=tokenizer, processor="proc"))
    entry_config = OmegaConf.create(
        {"actor_rollout_ref": {"model": {}, "rollout": {"custom": {"agent_framework": {}}}}}
    )

    monkeypatch.setattr(entry_module, "load_class_from_fqn", lambda *_args, **_kwargs: _RecordingFactory)
    assert entry_module.build_agent_framework(config=entry_config, gateway_manager=object()) == ("tokenizer", tokenizer)

    monkeypatch.setattr(entry_module, "load_class_from_fqn", lambda *_args, **_kwargs: _LegacyFactory)
    assert entry_module.build_agent_framework(config=entry_config, gateway_manager=object()) == ("legacy", "proc")
