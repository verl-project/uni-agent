# Contributor knowledge library

Start with the file or subsystem you intend to change. Each report shows its implementation and test paths, a timeline of PRs, short diff excerpts, reviewed decisions, and open candidates. Both editions use the same evidence. The English cards summarize decisions and risks; the Chinese source preserves the full review discussion. Search works offline.

| Subsystem | English | 中文 |
| --- | --- | --- |
| Framework and task ownership | [History](uni-agent-knowledge/references/atlas/architecture/README.en.md) | [历史档案](uni-agent-knowledge/references/atlas/architecture/README.zh.md) |
| Agent integration | [History](uni-agent-knowledge/references/atlas/agent-integration/README.en.md) | [历史档案](uni-agent-knowledge/references/atlas/agent-integration/README.zh.md) |
| Gateway and trajectories | [History](uni-agent-knowledge/references/atlas/gateway/README.en.md) | [历史档案](uni-agent-knowledge/references/atlas/gateway/README.zh.md) |
| Sandbox lifecycle and images | [History](uni-agent-knowledge/references/atlas/sandbox/README.en.md) | [历史档案](uni-agent-knowledge/references/atlas/sandbox/README.zh.md) |
| Routing and KV events | [History](uni-agent-knowledge/references/atlas/routing/README.en.md) | [历史档案](uni-agent-knowledge/references/atlas/routing/README.zh.md) |
| Tools and files | [History](uni-agent-knowledge/references/atlas/tools/README.en.md) | [历史档案](uni-agent-knowledge/references/atlas/tools/README.zh.md) |
| Test and CI scope | [History](uni-agent-knowledge/references/atlas/testing/README.en.md) | [历史档案](uni-agent-knowledge/references/atlas/testing/README.zh.md) |

For example, why does the router restart test reuse the same address and transport? Search for the test change from the repository root:

```sh
python skills/uni-agent-knowledge/scripts/query.py --pr 335 --limit 1
python skills/uni-agent-knowledge/scripts/query.py --module routing --lang en --paths-only
python skills/uni-agent-knowledge/scripts/query.py --module routing --source-path tests/uni_agent/agent_aware_router/collectors/test_zmq_transport.py
```

The result points to [the #302 routing card](uni-agent-knowledge/references/history/routing.md). #302 explains why a replacement publisher cannot inherit an old replay cursor. #335 changes the test teardown, not that contract. Follow the pinned source link before applying the decision to a different revision.

| Starting point | What it tells you |
| --- | --- |
| [Module guides](uni-agent-knowledge/references/coverage.md) | Where to look for the owning layer, callers, and relevant tests |
| [Skill entry](uni-agent-knowledge/SKILL.md) | Which guide and history topic to read for a task |
| [Card template](uni-agent-knowledge/references/history-card-template.md) | How to distinguish a PR's change, review rationale, later use, and current source |
| [Maintenance workflow](uni-agent-knowledge/references/maintenance.md) | When to add a decision, record reuse, revise a contract, or leave a PR in the index |

**Using the skill locally.** Open the files directly, or link `skills/uni-agent-knowledge/` into your client's personal skills directory. Link the directory rather than maintaining a second copy. For example, from the repository root on Linux or macOS:

```sh
mkdir -p "$HOME/.agents/skills" "$HOME/.claude/skills"
ln -s "$PWD/skills/uni-agent-knowledge" "$HOME/.agents/skills/uni-agent-knowledge"
ln -s "$PWD/skills/uni-agent-knowledge" "$HOME/.claude/skills/uni-agent-knowledge"
```

On Windows, from PowerShell in the repository root, create a directory junction for each client you use. Inspect an existing destination first; do not overwrite it.

```powershell
$source = (Resolve-Path './skills/uni-agent-knowledge').Path
foreach ($parent in @("$HOME/.agents/skills", "$HOME/.claude/skills")) {
    New-Item -ItemType Directory -Force -Path $parent | Out-Null
    $dest = Join-Path $parent 'uni-agent-knowledge'
    if (!(Test-Path -LiteralPath $dest)) {
        New-Item -ItemType Junction -Path $dest -Target $source
    }
}
```

**Checking sources.** The committed PR index is discovery metadata; a hit alone does not mean a proposal was accepted. Searching and verifying the distributed files require only Python's standard library. To refresh the cited discussions, run the following from a repository checkout with an authenticated GitHub CLI. Raw responses are kept in the ignored `.cache/uni-agent-knowledge/` directory. The strict check verifies provenance and matching discussion links; it does not verify the interpretation of a review.

```sh
python skills/uni-agent-knowledge/scripts/sync_history.py --cited-prs
python skills/uni-agent-knowledge/scripts/verify.py --require-history-evidence
```

The file-first workflow follows [BBuf's model PR history library](https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS/tree/6df1927a0c7f6083a1a9b9183fa49ef93cf4f4de/model-pr-optimization-history). Here the organizing unit is a subsystem of one repository rather than a framework/model pair. The cards, selected paths and evidence are specific to uni-agent.
