"""Exercise the script override against the pinned verl Hydra configs without starting Ray."""

import unittest
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from uni_agent.train import configure_prefix_sampling

CONFIG_DIR = Path(__file__).resolve().parents[2] / "verl/verl/trainer/config"
AF = "++actor_rollout_ref.rollout.custom.agent_framework."


def recipe(*args, mode="sync"):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(
            config_name="ppo_megatron_trainer",
            overrides=[
                f"trainer.v1.trainer_mode={mode}",
                "trainer.v1.sampler.max_off_policy_strategy=drop",
                "trainer.v1.sampler.sync_refill_failed_groups=true",
                "trainer.v1.separate_async.parameter_sync_step=4",
                "algorithm.filter_groups.enable=true",
                "data.train_batch_size=64",
                "actor_rollout_ref.actor.ppo_mini_batch_size=16",
                "actor_rollout_ref.rollout.n=8",
                AF + "agent_runners.task.runner_kwargs.task_config_path=custom.yaml",
                *args,
            ],
        )


class TestPrefixConfig(unittest.TestCase):
    def test_default_and_false_leave_recipe_unchanged(self):
        for args in ([], [AF + "prefix_sampling=false"]):
            cfg = recipe(*args)
            original = OmegaConf.to_container(cfg, resolve=False)
            configure_prefix_sampling(cfg)
            self.assertEqual(original, OmegaConf.to_container(cfg, resolve=False))

    def test_single_override(self):
        for mode in ("sync", "colocate_async", "separate_async"):
            with self.subTest(mode=mode):
                cfg = recipe(AF + "prefix_sampling=true", mode=mode)
                configure_prefix_sampling(cfg)
                af = cfg.actor_rollout_ref.rollout.custom.agent_framework
                self.assertEqual(af.framework_class_fqn, "uni_agent.prefix_framework.PrefixFramework")
                self.assertEqual(af.agent_runners.task.runner_kwargs.task_config_path, "custom.yaml")
                self.assertEqual(cfg.trainer.v1.trainer_mode, mode)
                sampler = cfg.trainer.v1.sampler
                self.assertEqual(sampler.custom_sampler.path, "pkg://uni_agent.prefix_buffer")
                expected = "BudgetSyncBuffer" if mode == "sync" else "BudgetAsyncBuffer"
                self.assertEqual(sampler.custom_sampler.name, expected)
                self.assertEqual(sampler.max_off_policy_strategy, "wait")
                self.assertFalse(sampler.sync_refill_failed_groups)
                self.assertFalse(cfg.algorithm.filter_groups.enable)

    def test_matched_baseline(self):
        cfg = recipe(AF + "fixed_rollout_budget=true")
        configure_prefix_sampling(cfg)
        self.assertFalse(cfg.actor_rollout_ref.rollout.custom.agent_framework.get("prefix_sampling", False))
        self.assertEqual(cfg.trainer.v1.sampler.custom_sampler.name, "BudgetSyncBuffer")

    def test_incompatible_overrides(self):
        for arg, message in (
            (AF + "use_tree_trajectory_manager=true", "linear"),
            (AF + "framework_class_fqn=another.Framework", "default"),
            ("trainer.v1.sampler.custom_sampler.name=OtherSampler", "default"),
            ("actor_rollout_ref.rollout.n=2", "rollout.n"),
            ("data.train_batch_size=16", "parameter_sync_step"),
        ):
            with self.subTest(arg=arg):
                cfg = recipe(AF + "prefix_sampling=true", arg, mode="separate_async")
                with self.assertRaisesRegex(ValueError, message):
                    configure_prefix_sampling(cfg)
