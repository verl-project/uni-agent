# RL Systems

Long-horizon agent RL stresses inference engines, GPU schedulers, and numerical stability in ways that single-turn RL rarely exposes: episodes span hundreds of turns over 128K–256K contexts, tool execution introduces heavy tail latency skew, and large MoE models rely on low-precision rollouts.

Uni-Agent pairs its decoupled [Agent Infrastructure](index.md) with co-optimized RL systems across three layers: **rollout serving**, **asynchronous scheduling**, and **training–inference consistency**.

---

## Rollout System Optimization

### Multi-Turn KV Eviction & Shared L2 KV Caching

In multi-turn agent rollouts, long-lived sessions interleave token generation with sandbox tool execution while growing a shared prefix across turns. Without capacity-aware routing and KV offloading, active requests evict idle prefixes of sessions waiting on tools—triggering repeated prefill recomputation (see [Agent Aware Router](agent-aware-router.md) for the full workload analysis and scoring strategy).

![Multi-turn KV eviction thrashing and rollout design with L2 KV sharing and cache-aware routing](../assets/kv-eviction-routing.png){ width="960" }

To solve both aggregate HBM capacity limits and cross-replica load skew, Uni-Agent combines two complementary components:

1. **Cross-Replica L2 KV Sharing (Mooncake)**: Evicted KV blocks offload to a distributed host-DRAM L2 pool via [Mooncake](https://github.com/kvcache-ai/Mooncake) rather than being discarded, allowing returning turns or migrated sessions to fetch cached prefixes over host interconnects instead of recomputing full contexts. See [`examples/agent_aware_router/mooncake_store/`](https://github.com/verl-project/uni-agent/tree/main/examples/agent_aware_router/mooncake_store) for setup instructions.
2. **Cache- and Capacity-Aware Routing**: The [Agent Aware Router](agent-aware-router.md) tracks real-time active block occupancy and streaming HBM prefix-hit ratios per replica using the Gateway's exact token prefixes, reserving HBM headroom via `load_threshold` and migrating excess load to underutilized replicas that fetch missed prefixes from L2.

See [RL Training Benchmarks](../benchmark/rl-training.md#asynchronous-rl-scheduling-throughput) for routing load-balance heatmaps and rollout serving speedups.

---

## Asynchronous RL Scheduling

Synchronous RL time-shares rollout and training on a single GPU pool, leaving GPUs idle behind long-tail agent trajectories. **Standalone Async** (also called `separate_async`) overlaps generation and policy updates across dedicated GPU pools, but static GPU partitioning can still underutilize resources when generation demand shifts across tasks and training stages.

![Execution timelines of synchronous colocated RL and standalone asynchronous RL](../assets/rl-training-systems.png){ width="960" }

Uni-Agent coordinates rollout and training through a streaming experience buffer and **partial rollouts**—pausing only model-side generation across weight updates while keeping sandboxes live—and supports two additional asynchronous modes in `verl`:

![Execution timelines of colocated and hybrid asynchronous RL scheduling](../assets/async-rl-scheduling.png){ width="960" }

- **Colocated Async (`colocate_async`)**: Shares a single GPU pool across rollout and training while oversubscribing episodes asynchronously across steps via partial rollouts. Once a full training batch is ready, in-flight generations pause, inference engines sleep to free HBM, all GPUs execute the policy update, and paused sessions resume from their exact Gateway token prefixes. Eliminates both straggler barriers and static partitioning bubbles without tuning a pool split ratio.
- **Hybrid Async**: Combines a dedicated standalone rollout pool (which serves continuously without sleep/wake cycles) with a colocated trainer–rollout pool that dynamically lends generation capacity whenever buffered groups drop below an adaptive watermark.

### Streaming Dispatch Dataloader

Coarse batch- or group-level prompt fetching creates concurrency troughs as long-horizon episodes finish unevenly. Pairing the experience buffer with a **streaming dispatch dataloader** dispatches the next prompt as soon as group slots free up across all in-flight sessions—keeping rollout replicas and pre-allocated sandbox pools saturated near peak capacity, stabilizing per-step staleness and length distributions, and resuming only missing sessions on checkpoint recovery.

![Session concurrency under Colocated Async without and with streaming dispatch](../assets/streaming-dataloader.png){ width="720" }

See [RL Training Benchmarks](../benchmark/rl-training.md#asynchronous-rl-scheduling-throughput) for end-to-end throughput speedups (up to **2.98×–3.2×** over synchronous training on 128K-context, 200-turn agent rollouts).

### Barrier-Free Integration with Laminar

Because the [Framework](framework.md) layer decouples agent execution from the training backend, Uni-Agent also integrates with [Laminar](https://github.com/verl-project/laminar) without modifying Task Runner workflows, sandboxes, or Gateway sessions. Laminar decouples weight publication from replica pulls via a tiered CPU-memory parameter relay and uses KV-guided dynamic repacking to avoid step-level broadcast stalls.

---

## Training–Inference Consistency

In asynchronous and quantized agent RL, the overall importance sampling ratio reflects both **policy staleness** (between rollout weights and trainer weights) and **system-level mismatch** (operator differences, MoE routing flips, and BF16/FP32 training vs. FP8/FP4 rollout precision gaps).

Uni-Agent's training stack supports two complementary mechanisms to reduce system-level mismatch at the source:

- **R3 MoE Router Replay**: The Gateway tracks expert routing metadata per token across turns so trainers can replay rollout expert selections and avoid discrete MoE routing divergence across engines.
- **Quantization-Aware Training (QAT) & Online Quantized Weight Sync**: Through [VeOmni](https://github.com/ByteDance-Seed/VeOmni), master weights remain in BF16/FP32 while actor forward passes apply fused quantize–dequantize operators matching rollout FP8/FP4 block scaling (keeping sensitive layers such as embeddings, `lm_head`, and MoE routers in BF16). Packed low-precision tensors and scales are exported directly to rollout workers in place, avoiding secondary quantization mismatch and HBM fragmentation.
