"""Add sandbox barriers to VERL colocate_async; retain its native sampler."""

from verl.trainer.ppo.v1.trainer_colocate_async import PPOTrainerColocateAsync


class SandboxPauseTrainer(PPOTrainerColocateAsync):
    def get_llm_client(self):
        client = super().get_llm_client()
        client.uniagent_sandbox_control = True
        return client

    def on_sample_end(self):
        self.agent_loop_manager.pause()
        self.checkpoint_manager.abort_replicas(reject_request=True)
        self.agent_loop_manager.wait_paused()
        self.checkpoint_manager.sleep_replicas()
        if self.curr_step_profile:
            self._stop_rollout_profiling()

    def on_step_end(self):
        super().on_step_end()
        self.agent_loop_manager.resume(self.global_steps)
