"""Collect official PR metadata. Raw API pages remain in repo-local ignored cache."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = "verl-project/uni-agent"
API = "repos/" + REPO
WEB = "https://github.com/" + REPO
SKILL = Path(__file__).resolve().parents[1]
ROOT = SKILL.parents[1]
INDEX = SKILL / "references/history/pr-index.json"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".index-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


class Collector:
    def __init__(self, cache, runner=None):
        self.cache = cache
        cache.mkdir(parents=True, exist_ok=False)
        self.runner = runner or self.gh
        self.receipt = {"repository": REPO, "complete": False, "pages": [], "errors": []}

    @staticmethod
    def gh(endpoint):
        # GET-only requests are safe to retry. Keep the final error free of raw
        # stderr and TimeoutExpired output, which can contain sensitive context.
        failure = "unknown"
        for attempt in range(3):
            try:
                process = subprocess.run(["gh", "api", endpoint], capture_output=True, timeout=120)
            except subprocess.TimeoutExpired:
                failure = "timeout after 120 seconds"
            else:
                if process.returncode == 0:
                    return process.stdout
                failure = f"exit {process.returncode}"
            if attempt < 2:
                time.sleep(attempt + 1)
        raise RuntimeError(f"gh api failed after 3 attempts ({failure}) for {endpoint}") from None

    def get(self, endpoint, filename):
        try:
            raw = self.runner(endpoint)
            obj = json.loads(raw)
            (self.cache / filename).write_bytes(raw)
            self.receipt["pages"].append(
                {
                    "endpoint": endpoint,
                    "file": filename,
                    "sha256": digest(raw),
                    "bytes": len(raw),
                    "count": len(obj) if isinstance(obj, list) else None,
                }
            )
            return obj
        except Exception as exc:
            self.receipt["errors"].append({"endpoint": endpoint, "error_type": type(exc).__name__})
            raise

    def pages(self, endpoint, prefix):
        records = []
        for page in range(1, 10001):
            sep = "&" if "?" in endpoint else "?"
            obj = self.get(f"{endpoint}{sep}per_page=100&page={page}", f"{prefix}-{page:04d}.json")
            if not isinstance(obj, list):
                raise ValueError("Expected array page")
            records.extend(obj)
            if len(obj) < 100:
                return records
        raise RuntimeError("Pagination safety limit exceeded")

    def save(self):
        atomic_json(self.cache / "manifest.json", self.receipt)


def tags(title):
    mapping = {
        "gateway": ["gateway", "trajectory", "session"],
        "sandbox": ["sandbox", "docker", "vefaas", "e2b"],
        "tools": ["toolbox", "editor", "shell", "tmux"],
        "agents": ["agent", "harness", "sidecar"],
        "tasks": ["task", "swe", "oracle", "reward"],
        "training": ["train", "verl", "rollout", "replay", "transferqueue"],
        "router": ["router", "routing", "cache"],
    }
    return sorted(k for k, terms in mapping.items() if any(t in title.lower() for t in terms))


def collect(cache, index=INDEX, prs=(), list_only=False, runner=None):
    if list_only and prs:
        raise ValueError("--list-only and --prs are mutually exclusive")
    c = Collector(cache, runner)
    try:
        pulls = c.pages(API + "/pulls?state=all&sort=created&direction=asc", "pulls")
        records = []
        for item in pulls:
            n = item["number"]
            if type(n) is not int or item["html_url"] != f"{WEB}/pull/{n}":
                raise ValueError("Unexpected PR identity/source")
            records.append(
                {
                    "number": n,
                    "title": item["title"],
                    "url": item["html_url"],
                    "state": item["state"],
                    "merged_at": item.get("merged_at"),
                    "created_at": item.get("created_at"),
                    "updated_at": item.get("updated_at"),
                    "author": (item.get("user") or {}).get("login"),
                    "base_sha": (item.get("base") or {}).get("sha"),
                    "head_sha": (item.get("head") or {}).get("sha"),
                    "modules": tags(item["title"]),
                    "module_assignment": "title_heuristic",
                }
            )
        if len({x["number"] for x in records}) != len(records):
            raise ValueError("Duplicate PR across pages; retry a fresh snapshot")
        if not list_only:
            for n in sorted(set(prs)):
                if n not in {x["number"] for x in records}:
                    raise ValueError("Requested PR absent from complete metadata list")
                detail = c.get(f"{API}/pulls/{n}", f"pr-{n}-detail.json")
                for kind, endpoint in [
                    ("files", f"pulls/{n}/files"),
                    ("reviews", f"pulls/{n}/reviews"),
                    ("inline-comments", f"pulls/{n}/comments"),
                    ("discussion", f"issues/{n}/comments"),
                ]:
                    items = c.pages(f"{API}/{endpoint}", f"pr-{n}-{kind}")
                    if (
                        kind == "files"
                        and detail.get("changed_files") is not None
                        and len(items) != detail["changed_files"]
                    ):
                        raise ValueError(
                            "PR files API coverage differs from changed_files; possible API cap or concurrent update"
                        )
        c.receipt.update(complete=True, total_prs=len(records), selected_prs=[] if list_only else sorted(set(prs)))
        c.save()
        # Snapshot provenance is portable; cache may be absent from another checkout.
        data = {
            "schema_version": 1,
            "repository": REPO,
            "captured_at": datetime.now(timezone.utc).isoformat(),
            "complete": True,
            "scope": "all pull requests metadata; pages are not an atomic GitHub snapshot",
            "module_assignment": "title_heuristic; not reviewed; may be empty or incorrect",
            "snapshot": {
                "directory": f".cache/uni-agent-knowledge/{cache.name}",
                "manifest_sha256": digest((cache / "manifest.json").read_bytes()),
            },
            "pull_requests": records,
        }
        atomic_json(index, data)
        return data
    except Exception as exc:
        if not c.receipt["errors"]:
            c.receipt["errors"].append({"stage": "collection_validation", "error_type": type(exc).__name__})
        c.receipt["complete"] = False
        c.save()
        raise


def require_checkout(root):
    if not (root / "uni_agent").is_dir() or not (root / "pyproject.toml").is_file():
        raise ValueError(
            "Sync requires a uni-agent repository checkout containing uni_agent/ and pyproject.toml. "
            "Run the script from its repository checkout; a separately copied personal skill is read-only."
        )


def cited_prs(history):
    pattern = re.compile(re.escape(WEB) + r"/pull/(\d+)(?=[#)/\s]|$)")
    numbers = {
        int(match)
        for document in history.glob("*.md")
        for match in pattern.findall(document.read_text(encoding="utf-8"))
    }
    if not numbers:
        raise ValueError("No official PR links found in history cards; check references/history before syncing.")
    return sorted(numbers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prs", nargs="+", type=int, default=[])
    mode.add_argument("--list-only", action="store_true")
    mode.add_argument("--cited-prs", action="store_true", help="Collect details for all PR links in history cards")
    args = parser.parse_args()
    if any(n <= 0 for n in args.prs):
        parser.error("PR numbers must be positive")
    try:
        require_checkout(ROOT)
        if args.cited_prs:
            args.prs = cited_prs(INDEX.parent)
    except ValueError as exc:
        parser.error(str(exc))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    result = collect(ROOT / ".cache/uni-agent-knowledge" / stamp, prs=args.prs, list_only=args.list_only)
    print(json.dumps({"count": len(result["pull_requests"]), "index": str(INDEX), "snapshot": result["snapshot"]}))


if __name__ == "__main__":
    main()
