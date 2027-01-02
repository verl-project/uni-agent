# Maintaining the PR history

A card answers a design question a future contributor will face. The local index can list every PR without giving each a card. Maintain the full English decision once, in `references/history/<topic>.md`. Readers and skill clients use that source; the generator includes its full text in the topic's `references/atlas/<topic>/README.md`. Edit the source card, not the rendered page. Current-code guides live in `references/modules/`. See the [template](history-card-template.md) and examples [#128](history/architecture.md) and [#235](history/sandbox.md).

## Decide what to update

Look up the interface, caller or replaced implementation and read the merged diff before classifying a PR. One change may both consume an old interface and introduce a new decision: explain the new decision once and cross-reference it from the old card.

| What landed? | What to do |
| --- | --- |
| A new public capability, ownership boundary or compatibility trade-off that the existing cards cannot explain | Add a primary card in the most relevant topic. Be precise about priority: #235 introduced the shared mount configuration, not the first use of a tool image. |
| A useful new consumer; the old contract and its rationale still hold | Add one reuse note naming the PR, caller and interface, with a link to the merged code. #259 is a consumer of #128. If it adds nothing beyond examples already documented, keep only the index entry. |
| A change that extends, narrows, replaces or removes an existing contract | Update the old card's subsequent history and current-code check. Retain the original reason. #280 changed provider eligibility; it was not merely another use of #128. Update the module guide if the interface changed. Add a separate card only if there is an independent design question. |
| Routine maintenance that changes no documented decision | Index only. If a referenced symbol moved, update the current-code pointer and its checked revision. |

An open proposal is not a current rule. Normally a closed, unmerged PR stays in the index. Keep a counterexample only when it documents a specific, verifiable trade-off that readers might otherwise misapply (#64 and #274). If a separate implementation landed later, cite its own evidence; similarity is not proof that the proposal was accepted. If nobody documented the motivation, say so.

## Ownership and cadence

| When | Who | What to verify |
| --- | --- | --- |
| During code review | Change author, or the person following an external contribution for that module | Choose a new card, reuse note, contract update or index only. Prepare necessary edits alongside the change, but do not call it adopted before it merges. |
| First pass after merge | Card author | Read the actual merge or squash commit and the full review exchange. Replace branch-head or floating links with permalinks. Carry missed updates into the next weekly pass. |
| Before a card is accepted | A second reviewer familiar with the module | Independently trace the speaker, the final disposition, the downstream relationship and one current call site. Ask adjacent module owners to check cross-module boundaries. Automated assistance can find sources or draft text; it cannot supply owner approval. Without a second reviewer, retain draft status. |
| Weekly, manually | Library maintainer; absent a rotation, the person doing this pass arranges module review | Compare new merges against the last completed manual pass. Revisit cards whose source was replaced, closed or moved. Assign outstanding checks rather than treating the index download date as an audit date. |

Use the two actual upstream SHAs in `git log --first-parent --oneline LAST_REVIEWED_SHA..NEW_MAIN_SHA`, then check each relevant PR's `merged_at` and final diff. Carry outstanding items from previous passes; for a first pass choose and record a starting point rather than claiming all earlier history was reviewed. Record **PR, disposition, source revision, drafter and reviewer (or pending)** in the maintenance change. Also record the weekly cutoff and outstanding work. This is a handoff procedure, not a named rotation or scheduled job.

## Rebuild and verify

1. Read the PR body for the author's rationale, then the original review, replies and final diff. Link short attributed excerpts; distinguish human and automated comments. Approval, closure or a reply saying “fixed” is not enough to establish what shipped. Check introduction against the preceding version, and reuse against an actual caller and merge order, not PR number or opening date.
2. Record the upstream revision and check date. Link a definition and a caller, test or counterexample. Update only the claims actually rechecked. Do not convert an old benchmark or a static read into a new test result.
3. Edit the [source scope](source-scope.json) when the pinned revision or selected paths change. Use a checkout with the full first-parent history; exact path matching does not follow old names across renames. One file can belong to multiple topics.
4. From the checkout root, run:

   ```sh
   python -B -X utf8 skills/uni-agent-knowledge/scripts/sync_history.py --cited-prs
   python -B -X utf8 skills/uni-agent-knowledge/scripts/discover_history.py
   python -B -X utf8 skills/uni-agent-knowledge/scripts/build_history.py
   python -B -X utf8 skills/uni-agent-knowledge/scripts/render_history.py
   python -B -X utf8 skills/uni-agent-knowledge/scripts/verify.py --require-history-evidence
   python -B -X utf8 skills/uni-agent-knowledge/scripts/query.py --pr 235 --limit 1
   ```

   Sync after adding upstream PR links. The sync script binds the generated index to a local REST snapshot; `--list-only` is useful for inventory but cannot supply all cited discussions for a strict audit. Discovery walks the pinned history and distinguishes primary cards, mentions, path-only matches and commits without reliable PR numbers. The watch list consists only of open PR title matches at collection time. A file touch does not establish intent.

   The build step extracts file inventories and bounded diff excerpts, keeping unmerged proposals distinct. Rendering produces one English report per topic. Run `--check` on each of the three generators after a rebuild; run the offline tool tests when changing the scripts. Replace 235 in the example with the updated primary PR, or look up the downstream PR and read its reuse note. Strict verification checks sources and links, not the merits of an interpretation.

5. Commit the authored sources, the hand-maintained scope and published Markdown. Leave `references/history/pr-index.json`, `references/evidence/*.json` and raw API responses out of Git. Reproducing the same output requires the same local snapshot and pinned Git objects; a new crawl may differ. Readers need neither the cache nor a rebuild. Mark unsupported claims as pending or remove them before review.
