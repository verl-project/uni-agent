"""Runtime compatibility patches for Ascend training."""


def apply_patch():
    from triton.backends import backends
    from verl.utils.kernel.linear_cross_entropy.triton import lce_asc

    def ensure_ascend_triton_driver():
        driver = lce_asc._triton_driver
        if driver is None:
            return
        if hasattr(driver, "_active"):
            if driver._active is not None:
                return
        elif driver.active is not driver.default:
            return
        try:
            ascend_backend = backends.get("ascend")
            if ascend_backend is not None and ascend_backend.driver.is_active():
                driver.set_active(ascend_backend.driver())
        except Exception:
            pass

    lce_asc._ensure_ascend_triton_driver = ensure_ascend_triton_driver


def enable_qwen35_gdn():
    from transformers.models.qwen3_5 import modeling_qwen3_5

    if modeling_qwen3_5.chunk_gated_delta_rule is not None:
        return

    def chunk_gated_delta_rule(query, key, value, g, beta, **kwargs):
        if query.device.type == "npu":
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule as ascend_chunk

            return ascend_chunk(query, key, value, g, beta, **kwargs)
        return modeling_qwen3_5.torch_chunk_gated_delta_rule(query, key, value, g, beta, **kwargs)

    # Transformers guards its import with a CUDA check. Select FLA when the actual tensor is on NPU.
    modeling_qwen3_5.chunk_gated_delta_rule = chunk_gated_delta_rule


def defer_fsdp2_optimizer_load():
    from functools import wraps

    from verl.utils.fsdp_utils import load_fsdp_optimizer, offload_fsdp_optimizer
    from verl.workers.engine.fsdp.transformer_impl import EngineTrainModeCtx, FSDPEngine

    original_switch = EngineTrainModeCtx._context_switch
    original_step = FSDPEngine.optimizer_step

    @wraps(original_switch)
    def context_switch(self, device):
        engine = self.engine
        if (
            device == "npu"
            and not self.disable_auto_offload
            and engine.engine_config.strategy == "fsdp2"
            and engine.is_optimizer_offload_enabled
        ):
            offload_params = engine.is_param_offload_enabled
            if offload_params:
                engine.to(device=device, model=True, optimizer=False, grad=True)
            engine._officebench_defer_optimizer_load = True
        else:
            original_switch(self, device)
            if device == "cpu" and not self.disable_auto_offload:
                engine._officebench_defer_optimizer_load = False

    @wraps(original_step)
    def optimizer_step(self):
        if not getattr(self, "_officebench_defer_optimizer_load", False):
            return original_step(self)

        try:
            load_fsdp_optimizer(self.optimizer, "npu")
            return original_step(self)
        finally:
            offload_fsdp_optimizer(self.optimizer)

    EngineTrainModeCtx._context_switch = context_switch
    FSDPEngine.optimizer_step = optimizer_step


apply_patch()
enable_qwen35_gdn()
defer_fsdp2_optimizer_load()
