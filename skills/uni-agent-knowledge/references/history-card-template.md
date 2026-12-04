# Decision card template

First use the [maintenance workflow](maintenance.md) to decide whether a change needs a card. Write one complete English account in the appropriate `references/history/<topic>.md` file. Start the second-level heading with the primary PR number so a lookup can go directly to the card. Replace all example links with upstream permalinks.

```markdown
## #<number>: <What will the next contributor need to decide?>

**Change.** [Primary PR](https://example.invalid/replace-with-upstream-pr).
What changed relative to the previous implementation? Link the merge commit or diff.
For a closed, unmerged PR, describe what it proposed and identify it as unmerged.

**Reason and disposition.** Attribute the reason to its source. Link the specific
review or comment and the author's reply; check what survived in the merged code.
Record whether a suggestion was accepted, narrowed, withdrawn or not confirmed.
If only the author explains the motivation, say so. Label automated reviews.
If the reason is unknown, leave it unknown.

**Reuse and subsequent changes.** Identify the [downstream PR](https://example.invalid/replace-with-upstream-pr),
the caller and interface it used. If it changed the original contract, explain
what changed and when. If no direct reuse was verified, give the revision or
date searched; do not conclude that nobody uses it.

**Check the current version.** Give the check date and upstream commit. Link the
[definition](https://example.invalid/replace-with-commit-and-lines) and a
[caller, test or counterexample](https://example.invalid/replace-with-commit-and-lines).
State when the rule applies, and distinguish source inspection, an author's
reported results and any test run performed for this card.
```

For a further use of an existing contract, add one sentence to the third paragraph: “PR #N uses interface X at caller Y; see the merged code here.” If support, ownership or compatibility changed, also update the current-version paragraph. [#128](history/architecture.md) distinguishes a consumer from an extension; [#235](history/sandbox.md) separates the author's motivation from a narrower review comment. If an upstream discussion is in another language, give its meaning in English and link the original; label translated quotations.
