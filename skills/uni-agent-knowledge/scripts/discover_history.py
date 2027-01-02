"""Trace selected implementation paths on a pinned first-parent Git history (offline).

Regenerates references/evidence/source-history.json and open-pr-watch.json.
The timeline records path intersection, not implementation rationale. Edited cards
and the source scope are inputs, never outputs. Use --check to detect stale views.
"""

import argparse
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

SKILL = Path(__file__).resolve().parents[1]
OFFICIAL = "verl-project/uni-agent"
SECTION = re.compile(r"^##[ \t]+(?:PR[ \t]+)?#(\d+)\b[^\n]*", re.M)
PR_URL = re.compile(r"https://github\.com/verl-project/uni-agent/pull/(\d+)\b")
SQUASH = re.compile(r"\(#([1-9]\d*)\)\s*$")
MERGE = re.compile(r"^Merge pull request #([1-9]\d*) from\s")
FULL_SHA = re.compile(r"[0-9a-f]{40}")


def git(repo, *args):
    cmd = ["git", "-C", str(repo), "--literal-pathspecs", "-c", "core.quotepath=false", *args]
    return subprocess.check_output(cmd).decode("utf-8")


def load(p):
    return json.loads(p.read_bytes())


def card_lookup(history):
    primary, mentions = {}, defaultdict(set)
    for page in sorted(history.glob("*.md")):
        body = page.read_text(encoding="utf-8-sig")
        sections = list(SECTION.finditer(body))
        for i, match in enumerate(sections):
            n = int(match.group(1))
            if n in primary:
                raise ValueError(f"More than one primary card for #{n}")
            primary[n] = page.stem
            section = body[match.end() : sections[i + 1].start() if i + 1 < len(sections) else len(body)]
            for ref in PR_URL.findall(section):
                if int(ref) != n:
                    mentions[int(ref)].add(n)
    return primary, mentions


def parse_log(raw, by_path, primary, mentions):
    entries, without_pr = [], []
    for record in raw.split("\x1e")[1:]:
        header, _, rest = record.partition("\n")
        commit, date, title = header.split("\0", 2)
        if not FULL_SHA.fullmatch(commit):
            raise ValueError(f"Invalid commit identity {commit!r}")
        paths = sorted(set(rest.splitlines()) & by_path.keys())
        if not paths:
            continue
        row = dict(
            commit=commit, date=date, title=title, paths=paths, topics=sorted({t for p in paths for t in by_path[p]})
        )
        match = MERGE.match(title) or SQUASH.search(title)
        if not match:
            without_pr.append(row)
            continue
        n = int(match[1])
        refs = sorted(mentions.get(n, ()))
        row.update(
            number=n,
            coverage="primary" if n in primary else ("reference" if refs else "unreviewed"),
            cards=([n] if n in primary else []) + refs,
        )
        entries.append(row)
    # Git traversal order (newest first), not committer timestamps. A PR may have multiple recorded touches.
    return entries, without_pr


def scope_paths(topics, tree):
    by_path = defaultdict(list)
    for topic, cfg in sorted(topics.items()):
        paths = cfg["paths"]
        if not paths or len(paths) != len(set(paths)):
            raise ValueError(f"Empty or duplicate source path in {topic}")
        for path in paths:
            if path not in tree:
                raise ValueError(f"Missing selected file at audited revision: {path}")
            by_path[path].append(topic)
    return dict(sorted(by_path.items()))


def watch(index, topics):
    if index["repository"] != OFFICIAL or index.get("complete") is not True:
        raise ValueError("Expected a complete official PR list")
    rows = []
    for pr in sorted(index["pull_requests"], key=lambda p: p["number"], reverse=True):
        if pr["state"] != "open" or pr["merged_at"] is not None:
            continue
        hits = {}
        for topic, cfg in sorted(topics.items()):
            words = [
                t
                for t in cfg["watch_terms"]
                if re.search(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])", pr["title"], re.I)
            ]
            if words:
                hits[topic] = words
        if hits:
            rows.append(
                {
                    "number": pr["number"],
                    "title": pr["title"],
                    "topics": sorted(hits),
                    "matched_terms": hits,
                    "url": pr["url"],
                }
            )
    return {
        "schema_version": 1,
        "repository": OFFICIAL,
        "as_of": index["captured_at"],
        "scope": "Open PR title matches at index capture; candidates only, no changed-file or merge evidence.",
        "entries": rows,
    }


def build(root=SKILL):
    refs = root / "references"
    config = load(refs / "source-scope.json")
    if config["repository"] != OFFICIAL or not FULL_SHA.fullmatch(config["revision"]):
        raise ValueError("Source scope must pin the official repository and a full commit SHA")
    rev, topics, repo = config["revision"], config["topics"], root.parents[1]
    if git(repo, "rev-parse", "--is-shallow-repository").strip() != "false":
        raise ValueError("Complete first-parent history required; fetch the unshallowed repository")
    if git(repo, "rev-parse", "--verify", rev + "^{commit}").strip() != rev:
        raise ValueError("Pinned source revision is not a commit")
    files = set(git(repo, "ls-tree", "-r", "--name-only", rev).splitlines())
    by_path = scope_paths(topics, files)
    raw = git(
        repo,
        "log",
        "--first-parent",
        "--diff-merges=first-parent",
        "--full-history",
        "--root",
        "--no-renames",
        "--no-notes",
        "--format=%x1e%H%x00%cs%x00%s",
        "--name-only",
        rev,
        "--",
        *by_path,
    )
    entries, unresolved = parse_log(raw, by_path, *card_lookup(refs / "history"))
    timeline = {
        "schema_version": 1,
        "repository": OFFICIAL,
        "revision": rev,
        "scope": (
            "Newest-first first-parent touches of exact scoped paths. GitHub squash/merge subjects identify PRs. "
            "Paths before renames and unselected files are outside coverage. A path hit is not a manual audit."
        ),
        "source_files": by_path,
        "entries": entries,
        "unattributed_commits": unresolved,
    }
    return {"source-history.json": timeline, "open-pr-watch.json": watch(load(refs / "history/pr-index.json"), topics)}


def render(data):
    # One timeline entry per line keeps regeneration diffs reviewable.
    fields = []
    for k, value in data.items():
        if isinstance(value, list):
            body = ",\n".join("    " + json.dumps(row, ensure_ascii=False) for row in value)
            rendered = ("[\n" + body + "\n  ]") if body else "[]"
        else:
            rendered = json.dumps(value, ensure_ascii=False, indent=2).replace("\n", "\n  ")
        fields.append("  " + json.dumps(k) + ": " + rendered)
    return ("{\n" + ",\n".join(fields) + "\n}\n").encode("utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="Verify both generated views without writing")
    args = p.parse_args()
    out = SKILL / "references/evidence"
    for name, data in build().items():
        path, contents = out / name, render(data)
        if args.check:
            if not path.exists() or path.read_bytes().replace(b"\r\n", b"\n") != contents:
                p.exit(1, f"{name} differs; regenerate the history views\n")
        else:
            out.mkdir(parents=True, exist_ok=True)
            path.write_bytes(contents)
        print(f"{name}: {len(data['entries'])} records")


if __name__ == "__main__":
    main()
