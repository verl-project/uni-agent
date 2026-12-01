"""Search the checked-in Markdown. No repository, cache or network required."""

import argparse
import json
import re
from pathlib import Path

SKILL = Path(__file__).resolve().parents[1]
WEB = "https://github.com/verl-project/uni-agent"
CARD = re.compile(r"^##[ \t]+(?:PR[ \t]+)?#(\d+)\b", re.M)
PR_LINK = re.compile(r"\[#(\d+)\]\(" + re.escape(WEB) + r"/pull/\1\)")
ALIASES = {
    "agents": {"agent-integration"},
    "router": {"routing"},
    "training": {"architecture", "gateway", "gateway-trajectory"},
    "sandbox": {"sandbox-lifecycle"},
    "gateway": {"gateway-trajectory"},
}


def module_matches(requested, assigned):
    return all(({m.lower()} | ALIASES.get(m.lower(), set())) & set(assigned) for m in requested)


def topic_inventory(root, modules=()):
    return {
        f.stem: f.relative_to(root).as_posix()
        for f in sorted((root / "references/history").glob("*.md"))
        if module_matches(modules, [f.stem])
    }


def atlas_paths(root, topic, lang):
    if not topic:
        return []
    return [
        p.relative_to(root).as_posix()
        for language in (("en", "zh") if lang == "both" else [lang])
        if (p := root / "references/atlas" / topic / f"README.{language}.md").is_file()
    ]


def path_matches(needle, path):
    needle = needle.replace("\\", "/").removeprefix("./").rstrip("/")
    return bool(needle and (path == needle or path.endswith("/" + needle) or path.startswith(needle + "/")))


def timeline(text):
    """Each dated PR row ends with the exact files touched in this topic."""
    for line in text.splitlines():
        if re.match(r"^\| \d{4}-\d\d-\d\d \|", line) and (link := PR_LINK.search(line)):
            paths_cell = line.rstrip("| ").rsplit(" | ", 1)[-1]
            yield int(link[1]), re.findall(r"`([^`]+)`", paths_cell), line


def diff_samples(page):
    """Read rendered samples, without inferring a changed symbol from a PR title or surrounding prose."""
    for part in re.split(r"(?m)(?=^### \[#\d+\])", page)[1:]:
        link = PR_LINK.match(part[4:])
        if link:
            for match in re.finditer(r"(?m)^- [\w-]+: \[`([^`]+)`\]\([^\n]+\n\n`{4}diff\n([\s\S]*?)\n`{4}", part):
                yield int(link[1]), [match[1]], match[2]


def atlas_hits(root, prs, modules, terms, source_path, symbol):
    pattern = re.compile(r"(?<!\w)" + re.escape(symbol) + r"(?!\w)") if symbol else None
    for topic in topic_inventory(root, modules):
        page = root / "references/atlas" / topic / "README.en.md"
        if not page.exists():
            continue
        s = page.read_text("utf-8-sig")
        hits = {}
        for n, files, text in diff_samples(s) if pattern else timeline(s):
            if any(requested != n for requested in prs) or (pattern and not pattern.search(text)):
                continue
            if source_path:
                files = [p for p in files if path_matches(source_path, p)]
                if not files:
                    continue
            if not all(q.casefold() in text.casefold() for q in terms):
                continue
            row = hits.setdefault(
                n,
                {
                    "kind": "sampled_diff" if pattern else "path_history",
                    "number": n,
                    "topic": topic,
                    "title": f"#{n}",
                    "path": page.relative_to(root).as_posix(),
                    "source": f"{WEB}/pull/{n}",
                    "matched_paths": [],
                    "snippet": text[:500],
                },
            )
            row["matched_paths"].extend(p for p in files if p not in row["matched_paths"])
        yield from hits.values()


def search(root, prs=(), modules=(), queries=(), limit=10, *, source_path=None, symbol=None):
    rx = [re.compile(rf"(?:/pull/|#){n}(?!\d)") for n in prs]
    matches = []
    if not (source_path or symbol):
        for f in sorted((root / "references").rglob("*.md")):
            dirs = f.relative_to(root / "references").parts[:-1]
            if "atlas" in dirs or not module_matches(modules, [*dirs, f.stem]):
                continue
            s = f.read_text("utf-8-sig")
            sections = [(s, None)]
            if dirs == ("history",) and (prs or queries) and CARD.search(s):
                marks = list(CARD.finditer(s))
                sections = [
                    (s[m.start() : end], int(m[1]))
                    for m, end in zip(marks, [x.start() for x in marks[1:]] + [len(s)], strict=True)
                ]
            for text, card in sections:
                if not all(r.search(text) for r in rx) or not all(q.casefold() in text.casefold() for q in queries):
                    continue
                lines = [line for line in text.splitlines() if all(q.casefold() in line.casefold() for q in queries)]
                snippet = next((line for line in lines if any(r.search(line) for r in rx)), next(iter(lines), text))
                result = {
                    "kind": "document",
                    "path": f.relative_to(root).as_posix(),
                    "topic": f.stem if dirs == ("history",) else None,
                    "title": text.splitlines()[0],
                    "source": sorted(set(re.findall(re.escape(WEB) + r"/(?:pull|issues)/\d+", text))),
                    "snippet": snippet[:500],
                    "snippet_truncated": len(snippet) > 500,
                }
                matches.append((0 if card in prs else 1 if card is not None else 3, result))
    if source_path or symbol or (prs or queries):
        matches.extend((2, row) for row in atlas_hits(root, prs, modules, queries, source_path, symbol))
    rows = [r for _, r in sorted(matches, key=lambda pair: pair[0])]
    results = rows[:limit]
    return {
        "total_matches": len(rows),
        "returned": len(results),
        "truncated": len(rows) > len(results),
        "results": results,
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
    p.add_argument("--source-path", help="Search scoped file-to-PR paths in the published PR timelines")
    p.add_argument("--symbol", help="Match an identifier only in diff excerpts printed in the Markdown cards")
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
