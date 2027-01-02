# Multi-Policy Multi-Agent RL (MARL)

!!! note "verl version scope"
    This recipe (`examples/multi_policy/`) currently targets **`verl <= release/v0.10.0`** (`6ae5e92`), before `verl#8978` (package reorganization), `verl#8855` (actor-based `LLMServerManager`), and `verl#8203` (`StreamingDataloader`). Its test suite lives in `examples/multi_policy/tests/` and is not run by default repository CI.

Complex agentic workflows often coordinate multiple specialized roles across orchestrator–worker hierarchies, directed acyclic graphs (DAGs), or agent teams. Uni-Agent extends its decoupled [Agent Infrastructure](../concepts/index.md) to **black-box multi-policy RL** so external multi-agent systems (MAS) can be trained without intrusive codebase modifications.

The full runnable recipe lives at [`examples/multi_policy/`](https://github.com/verl-project/uni-agent/tree/main/examples/multi_policy).

## Architecture

![Black-box multi-policy MARL architecture in Uni-Agent](../assets/marl-architecture.png){ width="960" }

Key design properties:

- **Unmodified external MAS execution**: The external MAS workflow executes inside a task sandbox with dynamically injected role-specific Gateway URLs.
- **Session-group orchestration**: Role sessions belonging to the same episode share an atomic lifecycle (finalize or abort together), isolating per-role trajectories while keeping outcome rewards synchronized.
- **Flexible role-to-policy routing**: Map roles to policies via `role_policy_mapping` in **one-to-one** (`n = m`), **all-shared** (`n = 1`), or **mixed** (`1 < n < m`) topologies.
- **Asymmetric asynchronous policy pools**: Finalized per-role trajectories and broadcast outcome rewards flow through a shared `TransferQueue` into independent asynchronous policy pools, each pairing its own trainer and weight synchronization with rollout capacity sized to that role's invocation frequency—eliminating cross-role straggler stalls.

## Reference Recipe: Search-MAS

We validate the multi-policy stack on **Search-MAS** ([`zehanzhu/search_mas_app`](https://github.com/zehanzhu/search_mas_app)), an external three-role retrieval-augmented QA workflow:

- **Verifier**: Checks whether retrieved evidence suffices to answer the question.
- **Searcher**: Queries a Wikipedia retrieval service when additional evidence is needed.
- **Answerer**: Synthesizes the final answer.

Each role runs an independent `Qwen3-4B` policy trained jointly with GRPO on multi-hop and open-domain QA tasks derived from Search-R1 using exact-match outcome rewards.

### Results

![Multi-policy black-box MARL on Search-MAS (3x Qwen3-4B)](../assets/marl-search-mas.png){ width="960" }

- **Joint policy improvement**: Over 60 steps, smoothed training rewards climb concurrently across all three roles (from `~0.16` to `0.35–0.44`), lifting held-out validation accuracy by **+30.0 points** (`5.0% → 35.0%`).
- **Asynchronous multi-policy speedup**: Eliminating cross-role straggler stalls reduces 30-step wall-clock time from `5.88 h` (sync) to `1.63 h` (async)—a **3.6× end-to-end speedup**.

## Quick Launch

Launch via `examples.multi_policy.main` (wrapped by `run_train.sh`) rather than `verl.trainer.main_ppo`, because `MultiPolicyTaskRunner` wires per-policy LLM clients and composed trainer configs:

```bash
POLICY_1_MODEL_PATH=/path/to/Qwen3-4B \
POLICY_2_MODEL_PATH=/path/to/Qwen3-4B \
POLICY_3_MODEL_PATH=/path/to/Qwen3-4B \
TRAIN_DATA=/path/to/train.parquet \
VAL_DATA=/path/to/val.parquet \
bash examples/multi_policy/run_train.sh
```

See [`examples/multi_policy/README.md`](https://github.com/verl-project/uni-agent/blob/main/examples/multi_policy/README.md) for the complete configuration reference, `role_policy_mapping`, per-role trajectory selectors (`examples/multi_policy/trajectory_selectors/`), and GPU pool sizing.
