"""Trainer-side V1 sampler extensions. No extra rollout is issued for an empty slot."""

from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer, ReplayBufferAsync


class _BudgetGuard:
    def __init__(self, **kwargs):
        if kwargs.get("max_off_policy_strategy") != "wait":
            raise ValueError("Use max_off_policy_strategy=wait. Dropping stale groups would change the budget.")
        kwargs["refill_fn"] = None
        super().__init__(**kwargs)

    def _terminal_eviction_reasons(self, global_steps, partition_id):
        if partition_id == "train" and self.failure_keys[partition_id]:
            # Ordinary invalid groups have a finished UID and zero rows. Failure
            # means the framework itself failed, possibly during a partial write.
            raise RuntimeError("Prefix framework error. Check the rollout worker logs. Refusing to refill.")
        return super()._terminal_eviction_reasons(global_steps, partition_id)

    def _materialize_batch(self, partition_id, selected_prompt_uids, partition_snapshot):
        batch = super()._materialize_batch(partition_id, selected_prompt_uids, partition_snapshot)
        if partition_id == "train" and not batch.keys:
            raise RuntimeError("No valid groups in the selected update. Rollout budget exhausted, no refill.")
        return batch


class BudgetSyncBuffer(_BudgetGuard, ReplayBuffer):
    """Synchronous V1 sampling with fail-fast handling for incomplete writes."""


class BudgetAsyncBuffer(_BudgetGuard, ReplayBufferAsync):
    """Retain V1 warmup, ready-first sampling and dropless version control."""
