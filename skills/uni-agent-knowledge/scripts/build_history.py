"""Compile dated PR/file evidence for the curated history topics. No network or model required.

First refresh sync_history.py --cited-prs, then run this script in the checkout.
Use --check for byte-for-byte verification; the pinned cache and merge objects
are required. Distribute the generated documents so ordinary queries need neither.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

SKILL = Path(__file__).resolve().parents[1]
REPO = "verl-project/uni-agent"
WEB = f"https://github.com/{REPO}"
SHA = re.compile(r"[0-9a-f]{40}")
SECTIONS = re.compile(r"^##\s+(?:PR\s+)?#(\d+)\b[^\n]*", re.M)
CITES = re.compile(re.escape(WEB) + r"/pull/(\d+)\b")
BLOB = re.compile(re.escape(WEB) + r"/blob/[0-9a-f]{40}/([^#)\s]+)")
HUNK = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@(.*)")
SAMPLE_FILES = 3


def read_json(path, digest=None):
    raw = path.read_bytes()
    if digest and hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Evidence hash mismatch: {path.name}")
    return json.loads(raw)


def topics(history_dir):
    """The card headings distinguish decisions from cited precedents and consumers."""
    result = {}
    for doc in sorted(history_dir.glob("*.md")):
        text = doc.read_text("utf-8-sig")
        heads = list(SECTIONS.finditer(text))
        if not heads:
            continue
        primary = {int(m[1]) for m in heads}
        links = defaultdict(set)
        paths = {}
        for i, m in enumerate(heads):
            number = int(m[1])
            end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
            body = text[m.end() : end]
            cited = set(map(int, CITES.findall(body)))
            paths[number] = set(BLOB.findall(body))
            if number not in cited:
                raise ValueError(f"{doc.name} has no canonical source for #{number}")
            for n in cited:
                links[n].add(number)
        result[doc.stem] = (primary, links, paths)
    if not result:
        raise ValueError("No history topics found")
    return result


def git(root, *args):
    return subprocess.check_output(
        ["git", "--no-replace-objects", "--literal-pathspecs", "-C", str(root), "-c", "diff.renameLimit=0", *args],
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_OPTIONAL_LOCKS": "0"},
    )


def fields(data):
    return data.decode("utf8").rstrip("\0").split("\0") if data else []


def kind(path):
    if path.startswith("tests/") or Path(path).name.startswith("test_"):
        return "test"
    if path.startswith("uni_agent/"):
        return "implementation"
    if path.startswith(".github/workflows/"):
        return "workflow"
    if path.startswith("examples/"):
        return "example"
    if path.startswith("docs/") or path.lower().endswith(".md"):
        return "documentation"
    return "other"


def file_row(path, status, added, removed, previous=None):
    row = {"path": path, "status": status, "kind": kind(path), "additions": added, "deletions": removed}
    if previous:
        row["previous_path"] = previous
    return row


def git_inventory(root, parent, commit):
    args = ["diff", "--no-ext-diff", "--no-textconv", "--find-renames=50%", "-l0"]
    names = iter(fields(git(root, *args, "--name-status", "-z", parent, commit, "--")))
    statuses = {}
    for status in names:
        path = next(names)
        previous = None
        if status[0] in "RC":
            previous, path = path, next(names)
        statuses[path] = (status[0], previous)
    stats = iter(fields(git(root, *args, "--numstat", "-z", parent, commit, "--")))
    rows = []
    labels = {"A": "added", "D": "removed", "M": "modified", "T": "type-changed", "R": "renamed", "C": "copied"}
    for stat in stats:
        plus, minus, path = stat.split("\t", 2)
        previous = None
        if not path:
            previous, path = next(stats), next(stats)
        status, old = statuses.pop(path)
        if previous != old:
            raise ValueError(f"Rename metadata disagrees: {path}")
        rows.append(
            file_row(
                path, labels[status], None if plus == "-" else int(plus), None if minus == "-" else int(minus), previous
            )
        )
    if statuses:
        raise ValueError(f"Incomplete file statistics at {commit}")
    return rows


def excerpts(patch, subject=""):
    """Prefer changed declarations and title terms over import/license boilerplate; preserve coordinates."""
    terms = set(re.findall(r"[a-z0-9]+", subject.lower())) - {
        "the",
        "from",
        "and",
        "when",
        "with",
        "for",
        "test",
        "feat",
        "fix",
        "tests",
        "add",
        "use",
        "after",
        "before",
    }
    terms = {term for term in terms if len(term) >= 3}

    def quality(text):
        words = re.findall(r"[a-z0-9]+", text.lower())
        return sum(any(word.startswith(term) for word in words) for term in terms)

    groups = []
    group = None
    old = new = 0
    for line in patch.splitlines():
        head = HUNK.match(line)
        if head:
            old, new = int(head[1]), int(head[2])
            group = {"header": line[:180], "lines": []}
            groups.append(group)
        elif group is not None and line:
            tag, body = line[0], line[1:]
            if tag in "+-" and body.strip():
                useful = quality(body) * 3 + int(bool(re.match(r"\s*(?:async def|def|class) ", body)))
                if re.match(r"\s*(?:#|//|from |import |@pytest\.mark\.(cpu|level))", body):
                    useful -= 2
                group["lines"].append(
                    (
                        useful,
                        {
                            "side": "after" if tag == "+" else "before",
                            "line": new if tag == "+" else old,
                            "text": body[:150],
                        },
                    )
                )
            old += tag in " -"
            new += tag in " +"

    def hunk_quality(index):
        g = groups[index]
        return quality(g["header"]) * 2 + max((rank for rank, _ in g["lines"]), default=0)

    selected = sorted(sorted(range(len(groups)), key=hunk_quality, reverse=True)[:2])
    for index in selected:
        group = groups[index]
        lines = group["lines"]
        ranked = sorted(range(len(lines)), key=lambda i: lines[i][0], reverse=True)
        keep = []
        for side in ("before", "after"):
            first = next((i for i in ranked if lines[i][1]["side"] == side), None)
            if first is not None:
                keep.append(first)
        keep.extend(i for i in ranked if i not in keep)
        group["lines"] = [lines[i][1] for i in sorted(keep[:3])]
    return [groups[i] for i in selected]


def sample(rows, preferred=()):
    """Prefer a representative implementation and a test before filling other slots."""
    text = [
        r
        for r in rows
        if r["kind"] != "other"
        and r["additions"] is not None
        and (r["additions"] or r["deletions"])
        and not r["path"].endswith("/__init__.py")
    ]
    text.sort(key=lambda r: (r["path"] not in preferred, -(r["additions"] + r["deletions"]), r["path"]))
    chosen = []
    for category in ("implementation", "test", "example", "documentation", "workflow"):
        first = next((r for r in text if r["kind"] == category), None)
        if first:
            chosen.append(first)
    chosen.extend(r for r in text if r not in chosen)
    return chosen[:SAMPLE_FILES]


class Snapshot:
    def __init__(self, root, index):
        if index.get("repository") != REPO or not index.get("complete"):
            raise ValueError("Incomplete or unofficial PR index")
        ref = index["snapshot"]
        self.directory = (root / ref["directory"]).resolve(strict=True)
        if not self.directory.is_relative_to((root / ".cache/uni-agent-knowledge").resolve()):
            raise ValueError("Unexpected snapshot directory")
        self.revision = ref["manifest_sha256"]
        manifest = read_json(self.directory / "manifest.json", self.revision)
        if not manifest["complete"] or manifest["errors"] or manifest["repository"] != REPO:
            raise ValueError("Incomplete or unofficial source snapshot")
        self.pages = {p["endpoint"]: p for p in manifest["pages"]}

    def read(self, endpoint):
        record = self.pages[f"repos/{REPO}/pulls/{endpoint}"]
        name = record["file"]
        if name != Path(name).name:
            raise ValueError("Unsafe page filename")
        return read_json(self.directory / name, record["sha256"])

    def proposal_files(self, n, count):
        files = []
        for page in range(1, count // 100 + 2):
            batch = self.read(f"{n}/files?per_page=100&page={page}")
            files.extend(batch)
            if len(batch) < 100:
                break
        if count != len(files) or len({f["filename"] for f in files}) != count:
            raise ValueError(f"Incomplete changed-file inventory: #{n}")
        return files


def git_samples(root, parent, rev, rows, preferred, subject, file_limit=SAMPLE_FILES, hunk_limit=2):
    for f in sample(rows, preferred)[:file_limit]:
        paths = [f["path"]] if "previous_path" not in f else [f["previous_path"], f["path"]]
        patch = git(
            root,
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            "--diff-algorithm=myers",
            "--no-indent-heuristic",
            "--find-renames=50%",
            "--unified=2",
            parent,
            rev,
            "--",
            *paths,
        )
        f["hunks"] = excerpts(patch.decode("utf8", "replace"), subject)[:hunk_limit]


def verify_merged_inventory(rows, api_files):
    # A multi-commit rebase can report only its last commit's SHA. Never present a tip delta as the full PR.
    def key(path, old, status, added, deleted):
        # Git represents binary stats as "-", while REST can return zeros.
        return path, old, status, added or 0, deleted or 0

    actual = {key(f["path"], f.get("previous_path"), f["status"], f["additions"], f["deletions"]) for f in rows}
    expected = {
        key(f["filename"], f.get("previous_filename"), f["status"], f["additions"], f["deletions"]) for f in api_files
    }
    if actual != expected:
        raise ValueError("First-parent change does not match captured PR files; check the merged commit range")


def backfill(root, discovery, detailed):
    """No conceptual attribution: these are verified changes only to the scope paths touched on main."""
    candidates = []
    if discovery["repository"] != REPO or not SHA.fullmatch(discovery["revision"]):
        raise ValueError("Expected official pinned path discovery")
    for hit in discovery["entries"]:
        n, rev = hit["number"], hit["commit"]
        if n in detailed:
            continue
        if not SHA.fullmatch(rev):
            raise ValueError("Invalid source history commit")
        parent = git(root, "rev-parse", "--verify", f"{rev}^1").decode().strip()
        paths = set(hit["paths"])
        if not paths or not paths <= discovery["source_files"].keys():
            raise ValueError(f"Discovery includes an unscoped path for #{n}")
        # Unrestricted name/numstat pass preserves rename identity even if its old path is outside the scope.
        rows = [f for f in git_inventory(root, parent, rev) if f["path"] in paths or f.get("previous_path") in paths]
        touched = {p for f in rows for p in (f["path"], f.get("previous_path")) if p in paths}
        if touched != paths:
            raise ValueError(f"First-parent diff does not account for discovery paths at {rev}")
        git_samples(root, parent, rev, rows, (), hit["title"], file_limit=1, hunk_limit=1)
        candidates.append(
            {
                "number": n,
                "subject": hit["title"],
                "date": hit["date"],
                "status": "merged",
                "revision": rev,
                "base_revision": parent,
                "url": f"{WEB}/pull/{n}",
                "diff_url": f"{WEB}/commit/{rev}",
                "coverage": "unreviewed",
                "role": "path-discovered",
                "comparison": "scoped-first-parent",
                "topics": hit["topics"],
                "files": sorted(rows, key=lambda f: f["path"]),
            }
        )
    return {
        "schema_version": 1,
        "repository": REPO,
        "revision": discovery["revision"],
        "scope": "Scoped paths only, not a full PR. Up to one hunk per delta; no reviewed decision.",
        "entries": candidates,
    }


def entry(root, snapshot, n, preferred=()):
    pr = snapshot.read(str(n))
    if pr["number"] != n or pr["html_url"] != f"{WEB}/pull/{n}" or pr["state"] != "closed":
        raise ValueError(f"Unexpected PR identity/state: #{n}")
    merged = bool(pr["merged_at"])
    rev = pr["merge_commit_sha"] if merged else pr["head"]["sha"]
    if not isinstance(rev, str) or not SHA.fullmatch(rev):
        raise ValueError(f"Missing revision for #{n}")
    if merged:
        parent = git(root, "rev-parse", "--verify", f"{rev}^1").decode().strip()
        rows = git_inventory(root, parent, rev)
        verify_merged_inventory(rows, snapshot.proposal_files(n, pr["changed_files"]))
        git_samples(root, parent, rev, rows, preferred, pr["title"])
    else:
        parent = pr["base"]["sha"]  # REST base ref, not claimed to be the three-dot merge base
        data = snapshot.proposal_files(n, pr["changed_files"])
        patches = {}
        rows = []
        for raw in data:
            f = file_row(
                raw["filename"], raw["status"], raw["additions"], raw["deletions"], raw.get("previous_filename")
            )
            patch = raw.get("patch")
            if not patch:
                f["patch_coverage"] = "not-supplied"  # no text, binary, or API omission
            else:
                lines = patch.splitlines()
                exact = (
                    sum(line.startswith("+") for line in lines) == f["additions"]
                    and sum(line.startswith("-") for line in lines) == f["deletions"]
                )
                f["patch_coverage"] = "matches-line-counts" if exact else "partial"
                patches[f["path"]] = patch
            rows.append(f)
        for f in sample(rows, preferred):
            if f["path"] in patches:
                f["hunks"] = excerpts(patches[f["path"]], pr["title"])
    return {
        "number": n,
        "date": pr["merged_at"] if merged else pr["closed_at"],
        "subject": pr["title"],
        "status": "merged" if merged else "closed-unmerged",
        "revision": rev,
        "base_revision": parent,
        "comparison": "first-parent" if merged else "unmerged-proposal",
        "url": pr["html_url"],
        "diff_url": f"{WEB}/commit/{rev}" if merged else f"{WEB}/pull/{n}/files",
        "files": sorted(rows, key=lambda f: f["path"]),
    }


def compile_topics(root, skill):
    history = skill / "references/history"
    index = read_json(history / "pr-index.json")
    snap = Snapshot(root, index)
    entries = {}
    docs = {}
    sections = topics(history)
    preferred = {number: paths for _, _, selected in sections.values() for number, paths in selected.items()}
    for topic, (primary, refs, _) in sections.items():
        members = []
        for n, owners in refs.items():
            if n not in entries:
                entries[n] = entry(root, snap, n, preferred.get(n, ()))
            members.append({**entries[n], "role": "primary" if n in primary else "cited", "cited_by": sorted(owners)})
        docs[topic + ".json"] = {
            "schema_version": 1,
            "topic": topic,
            "snapshot_sha256": snap.revision,
            "entries": sorted(members, key=lambda e: (e["date"], e["number"])),
        }
    discovery = read_json(skill / "references/evidence/source-history.json")
    docs["backfill-diffs.json"] = backfill(root, discovery, entries)
    return docs


def write_or_check(output, docs, check):
    names = {
        file.name for file in output.glob("*.json") if file.name not in {"source-history.json", "open-pr-watch.json"}
    }
    if names - set(docs):
        raise ValueError(f"Unexpected stale generated topics: {sorted(names - set(docs))}")
    if not check:
        output.mkdir(parents=True, exist_ok=True)
    for name, doc in docs.items():
        data = (json.dumps(doc, ensure_ascii=False, indent=2) + "\n").encode()
        dest = output / name
        if check:
            # CRLF may be applied to the tracked JSON by Git on Windows.
            if not dest.is_file() or dest.read_bytes().replace(b"\r\n", b"\n") != data:
                raise ValueError(f"Evidence differs: {name}")
        else:
            with tempfile.NamedTemporaryFile(dir=output, delete=False) as tmp:
                tmp.write(data)
            os.replace(tmp.name, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=SKILL / "references/evidence")
    parser.add_argument("--check", action="store_true", help="Verify outputs without writing them")
    args = parser.parse_args()
    docs = compile_topics(SKILL.parents[1], SKILL)
    write_or_check(args.out, docs, args.check)
    curated = [doc for doc in docs.values() if "topic" in doc]
    distinct = {e["number"] for doc in curated for e in doc["entries"]}
    pending = len(docs["backfill-diffs.json"]["entries"])
    print(f"{len(curated)} topics, {len(distinct)} detailed PRs, {pending} backfill entries")


if __name__ == "__main__":
    main()
