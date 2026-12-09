"""Opt-in entry: python -m uni_agent.sandbox_pause.main_ppo [normal VERL args]."""

from pathlib import Path

import hydra
import ray
from omegaconf import OmegaConf

import verl
from uni_agent.framework.entry import AgentFrameworkRolloutAdapter
from uni_agent.sandbox_pause.trainer import SandboxPauseTrainer
from verl.trainer.main_ppo import run_ppo
from verl.trainer.ppo.utils import need_critic, need_reference_policy
from verl.utils.config import validate_config
from verl.utils.device import auto_set_device
from verl.utils.logging_utils import configure_verl_logging


def validate_sandbox_config(config):
    if not config.trainer.use_v1 or config.trainer.v1.trainer_mode != "colocate_async":
        raise ValueError("sandbox pause v1 requires trainer.use_v1 + colocate_async")
    rollout = config.actor_rollout_ref.rollout
    if rollout.name != "vllm":
        raise ValueError("sandbox pause v1 supports only vLLM")
    pause = rollout.custom.agent_framework.get("sandbox_pause", {})
    if pause.get("enabled") is not True:
        raise ValueError("set rollout.custom.agent_framework.sandbox_pause.enabled=true")
    configured_adapter = rollout.agent.get("agent_loop_manager_class")
    if configured_adapter != "uni_agent.framework.entry.AgentFrameworkRolloutAdapter":
        raise ValueError("sandbox pause entry requires AgentFrameworkRolloutAdapter")
    if OmegaConf.select(config, "async_training.partial_rollout") is False:
        raise ValueError("sandbox pause requires native partial rollout to remain enabled")
    if not config.actor_rollout_ref.hybrid_engine:
        raise ValueError("sandbox pause v1 requires colocated hybrid_engine")


@ray.remote
class SandboxPauseTaskRunner:
    """Keep trainer_mode=colocate_async so VERL's topology/step logic is unchanged."""

    def run(self, config):
        import transfer_queue as tq

        configure_verl_logging()
        validate_sandbox_config(config)
        OmegaConf.resolve(config)
        config.transfer_queue.enable = True
        tq.init(config.transfer_queue)
        trainer = None
        adapter = None
        succeeded = False
        try:
            trainer = SandboxPauseTrainer(config=config)
            trainer.init()
            adapter = AgentFrameworkRolloutAdapter.create(
                config=config,
                llm_client=trainer.get_llm_client(),
                teacher_client=trainer.get_teacher_client(),
                reward_loop_worker_handles=trainer.get_reward_handles(),
            )
            adapter.resume(trainer.global_steps)
            trainer.fit(adapter)
            succeeded = True
        finally:
            try:
                if adapter is not None:
                    # Training termination is not a partial pause: cancel live
                    # runners so their sandbox contexts can clean up.
                    ray.get(adapter.framework_worker.shutdown.remote(), timeout=120)
            finally:
                tracking = getattr(trainer, "logger", None)
                if tracking is not None:
                    tracking.finish(exit_code=0 if succeeded else 1)
                tq.close()


@hydra.main(
    config_path=str(Path(verl.__file__).parent / "trainer" / "config"), config_name="ppo_trainer", version_base=None
)
def main(config):
    auto_set_device(config)
    validate_sandbox_config(config)
    validate_config(config=config, use_reference_policy=need_reference_policy(config), use_critic=need_critic(config))
    run_ppo(config, task_runner_class=SandboxPauseTaskRunner)


if __name__ == "__main__":
    main()
