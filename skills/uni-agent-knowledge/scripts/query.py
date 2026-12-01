"""Offline knowledge search. Repeated filters use AND semantics."""

import argparse
import json
import re
from pathlib import Path

SKILL = Path(__file__).resolve().parents[1]
CARD_HEADING = r"^##[ \t]+(?:PR[ \t]+)?#(\d+)\b"
# Navigation aliases, not an inferred dependency graph or semantic classification.
MODULE_ALIASES = {
    "agents": {"agents", "agent-integration"},
    "router": {"router", "routing"},
    "training": {"training", "architecture", "gateway", "gateway-trajectory"},
    "sandbox": {"sandbox", "sandbox-lifecycle"},
    "gateway": {"gateway", "gateway-trajectory"},
}


def module_matches(requested, assigned):
    names = {str(name).lower() for name in assigned}
    return bool(MODULE_ALIASES.get(requested.lower(), {requested.lower()}) & names)


WEB = "https://github.com/verl-project/uni-agent"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def atlas_paths(root, topic, lang):
    if not topic:
        return []
    folder = root / "references/atlas" / topic
    languages = ("en", "zh") if lang == "both" else (lang,)
    return [
        path.relative_to(root).as_posix()
        for language in languages
        if (path := folder / f"README.{language}.md").is_file()
    ]


def path_matches(needle, path):
    needle = needle.replace("\\", "/").removeprefix("./").rstrip("/")
    return path == needle or path.endswith("/" + needle) or path.startswith(needle + "/")


def match_changes(entry, queries, source_path, pattern):
    changes = []
    for file in entry["files"]:
        if source_path and not any(
            path_matches(source_path, path) for path in (file["path"], file.get("previous_path", "")) if path
        ):
            continue
        hunks = [
            hunk
            for hunk in file.get("hunks", [])
            if not pattern
            or pattern.search(hunk["header"])
            or any(pattern.search(line["text"]) for line in hunk["lines"])
        ]
        if pattern and not hunks:
            continue
        changes.append({**file, "hunks": hunks})
    searchable = [entry["subject"]]
    for f in changes:
        searchable.extend([f["path"], f.get("previous_path", "")])
        for hunk in f["hunks"]:
            searchable.append(hunk["header"])
            searchable.extend(line["text"] for line in hunk["lines"])
    if not changes or not all(any(q.casefold() in text.casefold() for text in searchable) for q in queries):
        return None
    tests = [f["path"] for f in entry["files"] if f["kind"] == "test"]
    return {
        "matching_files": changes[:5],
        "total_matching_files": len(changes),
        "test_paths": tests[:5],
        "total_test_paths": len(tests),
    }


def diff_sources(root, modules):
    directory = root / "references/evidence"
    topics = topic_inventory(root, modules)
    for topic, ref in topics.items():
        path = directory / f"{topic}.json"
        if path.exists():
            for entry in read_json(path)["entries"]:
                yield topic, ref, path, "inspected_diff", entry
    path = directory / "backfill-diffs.json"
    if path.exists():
        paths = read_json(directory / "source-history.json")["source_files"]
        for entry in read_json(path)["entries"]:
            for topic in entry["topics"]:
                if topic in topics:
                    scoped = [
                        f
                        for f in entry["files"]
                        if any(topic in paths.get(p, []) for p in (f["path"], f.get("previous_path")))
                    ]
                    yield topic, topics[topic], path, "backfill_diff", {**entry, "files": scoped}


def code_history(root, prs, modules, queries, source_path, symbol):
    """A symbol hit requires a sampled diff hunk; coverage is not a full call graph."""
    directory = root / "references/evidence"
    hits = []
    direct = set()
    pattern = re.compile(r"(?<!\w)" + re.escape(symbol) + r"(?!\w)") if symbol else None
    for topic, ref, evidence, kind, entry in diff_sources(root, modules):
        n = entry["number"]
        if (topic, n) in direct or not all(p == n for p in prs):
            continue
        match = match_changes(entry, queries, source_path, pattern)
        if not match:
            continue
        direct.add((topic, n))
        artifact = evidence.relative_to(root).as_posix()
        hit = {
            "kind": kind,
            "topic": topic,
            "path": ref if kind == "inspected_diff" else artifact,
            "number": n,
            "title": entry["subject"],
            "source": entry["url"],
            "diff_url": entry["diff_url"],
            "status": entry["status"],
            "comparison": entry.get("comparison"),
            "date": entry["date"],
            "revision": entry["revision"],
            "card_prs": entry.get("cited_by", []),
            "evidence_path": artifact,
            **match,
        }
        if kind == "backfill_diff":
            hit["card_coverage"] = "unreviewed"
        hits.append(hit)
    # A merge can establish a path touch; it never establishes a symbol hit or a design rationale.
    discovery = directory / "source-history.json"
    if discovery.exists() and not symbol:
        data = read_json(discovery)
        for entry in data["entries"]:
            n = entry["number"]
            if not all(p == n for p in prs):
                continue
            for topic in entry["topics"]:
                if (topic, n) in direct or not all(module_matches(m, [topic]) for m in modules):
                    continue
                paths = [
                    p
                    for p in entry["paths"]
                    if topic in data["source_files"].get(p, []) and (not source_path or path_matches(source_path, p))
                ]
                if not paths or not all(
                    q.casefold() in (entry["title"] + " " + " ".join(paths)).casefold() for q in queries
                ):
                    continue
                hits.append(
                    {
                        "kind": "source_history",
                        "topic": topic,
                        "path": discovery.relative_to(root).as_posix(),
                        "number": n,
                        "title": entry["title"],
                        "source": f"{WEB}/pull/{n}",
                        "diff_url": f"{WEB}/commit/{entry['commit']}",
                        "revision": entry["commit"],
                        "status": "merged",
                        "date": entry["date"],
                        "matched_paths": paths,
                        "card_coverage": entry["coverage"],
                    }
                )
    hits.sort(key=lambda item: item["date"], reverse=True)
    priority = {"inspected_diff": 0, "backfill_diff": 1, "source_history": 2}
    hits.sort(key=lambda item: priority[item["kind"]])
    return hits


def search(root, prs=(), modules=(), queries=(), limit=10, *, source_path=None, symbol=None):
    if source_path or symbol:
        return result_page(code_history(root, prs, modules, queries, source_path, symbol), limit)
    candidates = []
    pr_patterns = [re.compile(rf"(?:/pull/|#){n}(?!\d)") for n in prs]
    index = root / "references/history/pr-index.json"
    if index.exists():
        for row in json.loads(index.read_text(encoding="utf-8-sig"))["pull_requests"]:
            candidates.append(
                {
                    "kind": "pr_metadata",
                    "path": index.relative_to(root).as_posix(),
                    "number": row["number"],
                    "modules": row.get("modules", []),
                    "title": row["title"],
                    "source": row["url"],
                    "module_assignment": row.get("module_assignment"),
                    "text": json.dumps(row, ensure_ascii=False),
                }
            )
    for path in sorted((root / "references").rglob("*.md")):
        if "atlas" in path.relative_to(root / "references").parts[:-1]:
            continue  # generated reading views do not duplicate the underlying decisions in search
        text = path.read_text(encoding="utf-8-sig")
        parts = [(text, None)]
        if (prs or queries) and path.parent == index.parent:
            headings = list(re.finditer(CARD_HEADING, text, re.MULTILINE))
            if headings:
                starts = [m.start() for m in headings]
                parts = [(text[: starts[0]], None)] if starts[0] else []
                parts.extend(
                    (text[m.start() : end], int(m[1]))
                    for m, end in zip(headings, [*starts[1:], len(text)], strict=True)
                )
        for text, card_pr in parts:
            sources = re.findall(r"https://github\.com/verl-project/uni-agent/(?:pull|issues)/\d+", text)
            candidates.append(
                {
                    "kind": "document",
                    "path": path.relative_to(root).as_posix(),
                    "title": text.splitlines()[0] if text else path.stem,
                    "source": sorted(set(sources)),
                    "text": text,
                    "card_pr": card_pr,
                    "topic": path.stem if path.parent == index.parent else None,
                    "modules": [*path.relative_to(root / "references").parts[:-1], path.stem],
                }
            )
    # A card's own PR precedes mentions in other cards, then navigation and raw metadata.
    candidates.sort(key=lambda i: (i.get("card_pr") not in prs, i.get("card_pr") is None, i["kind"] != "document"))
    matches = []
    for item in candidates:
        text = item["text"].lower()
        if not all(item.get("number") == n or p.search(text) for n, p in zip(prs, pr_patterns, strict=True)):
            continue
        if not all(module_matches(m, item["modules"]) for m in modules):
            continue
        if not all(q.lower() in text for q in queries):
            continue
        row = {k: v for k, v in item.items() if k not in {"text", "card_pr"}}
        # Bounded display is explicit; full local document remains authoritative.
        lines = [line for line in item["text"].splitlines() if all(q.lower() in line.lower() for q in queries)]
        matched = next(
            (line for line in lines if any(p.search(line) for p in pr_patterns)), next(iter(lines), item["text"])
        )
        row["snippet"] = matched[:500]
        row["snippet_truncated"] = len(matched) > 500
        matches.append(row)
    if (queries or prs) and not any(item.get("topic") for item in matches):
        # When no curated decision answers the request, try actual diffs before generic descriptions.
        matches = code_history(root, prs, modules, queries, None, None) + matches
    return result_page(matches, limit)


def topic_inventory(root, modules=()):
    """Only list topics with an actual history document."""
    topics = {}
    for doc in sorted((root / "references/history").glob("*.md")):
        if not all(module_matches(module, [doc.stem]) for module in modules):
            continue
        topics[doc.stem] = doc.relative_to(root).as_posix()
    return topics


def result_page(matches, limit):
    limit = len(matches) if limit is None else limit
    return {
        "total_matches": len(matches),
        "returned": min(limit, len(matches)),
        "truncated": len(matches) > limit,
        "results": matches[:limit],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("terms", nargs="*", help="Additional literal search terms (AND)")
    p.add_argument("--pr", action="append", type=int, default=[])
    p.add_argument("--module", action="append", default=[], help="Topic or module alias, e.g. router")
    p.add_argument("--query", action="append", default=[])
    p.add_argument("--limit", type=int, help="Maximum output rows (default 10 for search; all for path lists)")
    p.add_argument("--list", action="store_true", help="List history topics")
    p.add_argument("--paths-only", action="store_true", help="Print matching reading paths relative to the skill")
    p.add_argument("--source-path", help="Search changed filenames or repository paths in inspected PRs")
    p.add_argument("--symbol", help="Match an identifier in sampled diff hunks (not a complete symbol index)")
    p.add_argument("--lang", choices=("en", "zh", "both"), default="both", help="Language of atlas reading paths")
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error("limit must be positive")
    terms = [*args.query, *args.terms]
    if args.list:
        if args.pr or terms or args.source_path or args.symbol:
            p.error("--list accepts --module, --paths-only and --limit, not search terms")
        topics = topic_inventory(SKILL, args.module)
        for slug in list(topics)[: args.limit]:
            paths = atlas_paths(SKILL, slug, args.lang)
            if args.paths_only:
                for doc in paths:
                    print(doc)
            else:
                print(f"{slug}\t" + "\t".join(paths))
        return
    # An unqualified reading request means the topic catalog, not arbitrary metadata files.
    if args.paths_only and not (args.pr or terms or args.source_path or args.symbol):
        topics = topic_inventory(SKILL, args.module)
        paths = [path for topic in topics for path in atlas_paths(SKILL, topic, args.lang)]
        for path in paths[: args.limit]:
            print(path)
        return
    results = search(
        SKILL,
        args.pr,
        args.module,
        terms,
        None if args.paths_only else (args.limit or 10),
        source_path=args.source_path,
        symbol=args.symbol,
    )
    for row in results["results"]:
        row["reading_paths"] = atlas_paths(SKILL, row.get("topic"), args.lang)
    if args.paths_only:
        paths = dict.fromkeys(path for row in results["results"] for path in row["reading_paths"])
        for path in list(paths)[: args.limit]:
            print(path)
    else:
        print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
