"""Verify local knowledge provenance and references; never certify semantic truth."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import unquote

SKILL = Path(__file__).resolve().parents[1]
OFFICIAL = "https://github.com/verl-project/uni-agent"
PR_URL = re.compile(re.escape(OFFICIAL) + r"/pull/(\d+)(?=$|[\s#/?),.>])")
CARD_HEADING = re.compile(r"^##[ \t]+(?:PR[ \t]+)?#(\d+)\b[^\n]*", re.MULTILINE)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def history_urls(endpoint, file):
    pattern = r"repos/verl-project/uni-agent/(pulls|issues)/(\d+)/(comments|reviews)\?per_page=100&page=\d+"
    match = re.fullmatch(pattern, endpoint)
    if not match:
        return set()
    resource, number, stream = match.groups()
    prefixes = {
        ("pulls", "comments"): "discussion_r",
        ("pulls", "reviews"): "pullrequestreview-",
        ("issues", "comments"): "issuecomment-",
    }
    prefix = prefixes.get((resource, stream))
    urls = set()
    for record in json.loads(file.read_bytes()):
        if isinstance(record, dict) and type(record.get("id")) is int:
            expected = f"{OFFICIAL}/pull/{number}#{prefix}{record['id']}"
            if prefix and record.get("html_url") == expected:
                urls.add(expected)
    return urls


def validate(root, repo_root=None, require_history_evidence=False):
    errors, warnings = [], []
    repo_root = repo_root or root.parents[1]
    index = root / "references/history/pr-index.json"
    numbers = set()
    captured = set()
    evidence = set()
    cited = set()
    try:
        data = json.loads(index.read_text(encoding="utf-8-sig"))
        if data.get("repository") != "verl-project/uni-agent" or data.get("complete") is not True:
            errors.append("Index must identify official repository and complete collection")
        for row in data["pull_requests"]:
            number = row.get("number")
            if type(number) is not int or number <= 0 or number in numbers:
                errors.append(f"Invalid/duplicate PR identity: {number}")
            numbers.add(number)
            if row.get("url") != f"{OFFICIAL}/pull/{number}":
                errors.append(f"Noncanonical PR source: {number}")
            if row.get("module_assignment") != "title_heuristic":
                errors.append(f"Unlabeled heuristic module assignment: {number}")
        snapshot = data.get("snapshot")
        if require_history_evidence and not snapshot:
            errors.append("Strict evidence check requires an indexed raw snapshot")
        if snapshot:
            directory = (repo_root / snapshot["directory"]).resolve()
            cache_root = (repo_root / ".cache/uni-agent-knowledge").resolve()
            if not directory.is_relative_to(cache_root):
                errors.append("Snapshot path outside allowed cache")
            elif not directory.exists():
                warnings.append("Raw cache absent; snapshot hashes not reverified on this checkout")
                if require_history_evidence:
                    errors.append("Strict evidence check requires the raw cache")
            else:
                manifest = directory / "manifest.json"
                if not manifest.exists() or sha(manifest) != snapshot["manifest_sha256"]:
                    errors.append("Snapshot manifest hash mismatch")
                else:
                    receipt = json.loads(manifest.read_text(encoding="utf-8-sig"))
                    if receipt.get("complete") is not True or receipt.get("errors"):
                        errors.append("Snapshot is incomplete or reports failures")
                    if require_history_evidence:
                        captured.update(receipt.get("selected_prs", []))
                    for page in receipt["pages"]:
                        file = (directory / page["file"]).resolve()
                        if not file.is_relative_to(directory) or not file.is_file():
                            errors.append("Missing/unsafe snapshot page")
                        elif sha(file) != page["sha256"]:
                            errors.append(f"Snapshot page hash mismatch: {page['file']}")
                        elif require_history_evidence:
                            evidence.update(history_urls(page["endpoint"], file))
                        if not page["endpoint"].startswith("repos/verl-project/uni-agent/"):
                            errors.append("Snapshot endpoint is not official repository")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(f"Cannot validate index/snapshot: {type(exc).__name__}")

    docs = sorted(root.rglob("*.md"))
    cards = 0
    card_sections = 0
    for doc in docs:
        text = doc.read_text(encoding="utf-8-sig")
        rel = doc.relative_to(root).as_posix()
        for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", text):
            target = target.strip().strip("<>")
            if target.startswith(("http:", "https:", "mailto:", "#")):
                continue
            local = unquote(target.split("#", 1)[0])
            if local and not (doc.parent / local).exists():
                errors.append(f"Missing reference: {rel} -> {target}")
        # A curated history card must cite at least one canonical upstream PR.
        is_card = ("history/" in rel or "cards/" in rel) and doc.name.lower() not in (
            "readme.md",
            "index.md",
            "open-pr-watch.md",
        )
        if is_card:
            cards += 1
            refs = PR_URL.findall(text)
            if not refs:
                errors.append(f"Curated card missing official PR source: {rel}")
            headings = list(CARD_HEADING.finditer(text))
            card_sections += len(headings)
            for i, heading in enumerate(headings):
                end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
                if heading[1] not in PR_URL.findall(text[heading.end() : end]):
                    errors.append(f"Card #{heading[1]} missing own PR source in body: {rel}")
            for number in refs:
                if int(number) not in numbers:
                    errors.append(f"Card PR absent from index: {rel} #{number}")
            if require_history_evidence:
                for number in sorted(set(map(int, refs)) - captured):
                    errors.append(f"Card PR absent from selected snapshot: {rel} #{number}")
                for url in re.findall(re.escape(OFFICIAL) + r"/pull/\d+#[\w-]+", text):
                    cited.add(url)
                    if url not in evidence:
                        errors.append(f"Missing matching PR discussion evidence: {rel} -> {url}")
    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "indexed_prs": len(numbers),
        "documents_checked": len(docs),
        "cards_checked": cards,
        "card_sections_checked": card_sections,
        "history_evidence_required": require_history_evidence,
        "history_anchors_verified": len(cited & evidence) if require_history_evidence else None,
        "scope": "Integrity and source coverage only; not a factual/manual diff audit",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require-history-evidence",
        action="store_true",
        help="Require the indexed cache and verify history discussion links against its original REST records.",
    )
    args = parser.parse_args()
    result = validate(SKILL, require_history_evidence=args.require_history_evidence)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
