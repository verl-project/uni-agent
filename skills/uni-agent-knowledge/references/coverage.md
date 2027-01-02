# Coverage and provenance

The six [module guides](../../README.md) describe the framework, agent integration, Gateway, sandbox, tools and routing at [upstream commit be7acb00](https://github.com/verl-project/uni-agent/tree/be7acb0039dc4302ceb19c1c04cf3c085641d76a), checked on December 1, 2026. They identify owners and callers, not every provider, task or training backend. On another revision, start from the named symbols and inspect the differences.

## From a file to a decision

Open a topic in the [report directory](../../README.md) or run `query.py --source-path <path>`. At the pinned revision, 49 selected implementation, test and CI paths account for 103 first-parent changes with identifiable PR numbers: 12 have primary cards, 11 are cited by a card, and 80 were found only by path. Two more commits could not be reliably attributed to a PR. These are counts for the selected paths, not the whole repository.

The seven topics contain 14 primary cards. Two are closed, unmerged proposals (#64 and #274), so they do not appear as landed changes in the timeline. #335 is a reuse note on #302, not a separate decision.

| Topic | Questions covered |
| --- | --- |
| [Architecture](history/architecture.md) | #25: why the Gateway sits outside the trainer; #128: who rewrites the session URL |
| [Agent integration](history/agent-integration.md) | #168: whether a CLI recipe needs another launcher; #174: which inputs OpenClaw accepts |
| [Gateway](history/gateway.md) | #224: what to do with an unsupported request option; #64: cleanup after reserving a branch (unmerged); #333: whether a rollback left trainable output |
| [Sandbox](history/sandbox.md) | #170: exposing a sidecar without losing the task image's PATH; #235: mounting a tool image and exposing selected commands |
| [Routing](history/routing.md) | #302: which replay cursor survives a publisher restart; #335 reuses the regression test |
| [Tools](history/tools.md) | #316: preserving bytes outside an edit; #325: testing the intended large-write fallback |
| [Testing](history/testing.md) | #141: limits of a CPU routing test; #274: which revision a proposed comment-triggered test would check (unmerged) |

A card distinguishes the original change, the reason discussed in review, what was actually adopted, and later use or revision. #128 and #235 retain their November 18 source checks. Other cards were checked against `541ec633` on November 20; the current-code sections for #302 and #333 were checked again at `be7acb00` on December 1. A card's check date is neither the PR opening date nor its merge date. If a direct downstream user has not been verified, the card says so.

Reports include timelines, bounded diff excerpts and links to the full upstream changes. A symbol search covers only published excerpts; a miss does not establish that the symbol never changed. Open candidates are title matches as of the collection date, not evidence of landed behavior.

## What verification establishes

The [maintenance workflow](maintenance.md) rebuilds file inventories and structured diffs locally. The generated `history/pr-index.json` contains navigation metadata. A completed REST crawl reached the end of pagination; it is not an atomic snapshot across pages. Issues and PRs share numbering. Title-based module tags (`title_heuristic`) can miss cross-module changes.

For selected PRs, the sync script saves details, changed files, submitted reviews, inline comments and conversation pages under the ignored repository directory `.cache/uni-agent-knowledge/`. The manifest records endpoints, page counts, sizes, SHA-256 digests and completion; the index binds the manifest by its hash. A failed sync does not replace the old index. These REST records do not include GraphQL thread resolution or outdated status. Approval or merge does not establish that every suggestion was accepted, and a truncated patch is not the complete diff.

A clean checkout can verify the distributed Markdown and its local links without a cache. After syncing, strict verification can also check upstream PR identities, discussion anchors and snapshot hashes. As a quick retrieval check, #302 should return its primary card; #335 should find the reuse note on that same card. A metadata hit alone is not a reviewed decision. To verify behavior, inspect the pinned implementation and tests; a passing documentation check is not a new training or integration run.
