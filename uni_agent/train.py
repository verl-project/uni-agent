"""Run verl PPO with optional Uni-Agent prefix sampling configured before trainer creation."""

import hydra
from omegaconf import OmegaConf


def configure_prefix_sampling(config):
    af = OmegaConf.select(config, "actor_rollout_ref.rollout.custom.agent_framework")
    if af is None:
        return
    enabled = af.get("prefix_sampling", False)
    baseline = af.get("fixed_rollout_budget", False)
    if type(enabled) is not bool or type(baseline) is not bool:
        raise ValueError("prefix_sampling and fixed_rollout_budget must be booleans")
    if not (enabled or baseline):
        return

    trainer = config.trainer.v1
    mode = trainer.trainer_mode
    if mode not in ("sync", "colocate_async", "separate_async"):
        raise ValueError(f"Unsupported trainer mode {mode!r}")
    if af.get("use_tree_trajectory_manager", False):
        raise ValueError("Prefix replay requires linear GatewaySession trajectories")
    if enabled and config.actor_rollout_ref.rollout.n < 3:
        raise ValueError("Prefix sampling requires rollout.n >= 3 for skewed binary rewards")
    if mode == "separate_async":
        updates = trainer.separate_async.parameter_sync_step
        if config.data.train_batch_size != updates * config.actor_rollout_ref.actor.ppo_mini_batch_size:
            raise ValueError("separate_async requires train_batch_size = parameter_sync_step * ppo_mini_batch_size")

    custom = trainer.sampler.custom_sampler
    if af.get("framework_class_fqn") or custom.path or custom.name:
        raise ValueError("Prefix sampling requires the default Uni-Agent framework and verl sampler")

    # The V1 buffer is built before the rollout adapter. Disable trainer-side
    # filtering and refill together so discarded groups still spend their slot.
    OmegaConf.update(af, "framework_class_fqn", "uni_agent.prefix_framework.PrefixFramework", force_add=True)
    custom.path = "pkg://uni_agent.prefix_buffer"
    custom.name = "BudgetSyncBuffer" if mode == "sync" else "BudgetAsyncBuffer"
    trainer.sampler.max_off_policy_strategy = "wait"
    trainer.sampler.sync_refill_failed_groups = False
    config.algorithm.filter_groups.enable = False


@hydra.main(config_path="pkg://verl.trainer.config", config_name="ppo_trainer", version_base=None)
def main(config):
    from verl.trainer.main_ppo import main as verl_main

    configure_prefix_sampling(config)
    verl_main(config)


if __name__ == "__main__":
    main()
