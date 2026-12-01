# Contributor knowledge library

Use this library before changing a module to find its owner, the review that explains a design choice, and the code that still enforces it. The [module guides and PR cards](uni-agent-knowledge/references/coverage.md) are written in Chinese. Readers and skill clients use the same files; no service or model credentials are needed to search them.

For example, why does the router restart test reuse the same address and transport? Search for the test change from the repository root:

```sh
python skills/uni-agent-knowledge/scripts/query.py --pr 335 --limit 1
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

The organization into topic guides, PR history and offline search was inspired by [BBuf's collection](https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS/tree/97d0c79da43c4cac6ed417d7f0d5269aeac38010). The cards and tools here describe this repository.
