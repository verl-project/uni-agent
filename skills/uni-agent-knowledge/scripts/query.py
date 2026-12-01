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


def search(root, prs=(), modules=(), queries=(), limit=10):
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
    return {
        "total_matches": len(matches),
        "returned": min(limit, len(matches)),
        "truncated": len(matches) > limit,
        "results": matches[:limit],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pr", action="append", type=int, default=[])
    p.add_argument("--module", action="append", default=[])
    p.add_argument("--query", action="append", default=[])
    p.add_argument("--limit", type=int, default=10)
    args = p.parse_args()
    if args.limit < 1:
        p.error("limit must be positive")
    print(json.dumps(search(SKILL, args.pr, args.module, args.query, args.limit), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
