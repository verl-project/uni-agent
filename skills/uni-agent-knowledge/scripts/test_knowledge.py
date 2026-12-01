"""Offline behavior checks; fixtures are plumbing, not real incident evidence."""

import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import query
import sync_history as sync
import verify


def row(n):
    return {"number": n, "title": "sandbox editor timeout", "html_url": f"{sync.WEB}/pull/{n}", "state": "closed"}


class KnowledgeTests(unittest.TestCase):
    def test_changed_paths_and_symbols_need_file_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            evidence = root / "references/evidence"
            evidence.mkdir(parents=True)
            history = root / "references/history"
            history.mkdir()
            (history / "routing.md").write_text("# Routing\n## #2: Restart\nReason.", encoding="utf-8")
            (history / "pr-index.json").write_text(
                json.dumps(
                    {"pull_requests": [row(99) | {"title": "node.py restart_cursor", "url": sync.WEB + "/pull/99"}]}
                )
            )
            changed = {
                "path": "src/node.py",
                "kind": "implementation",
                "previous_path": "lib/old_node.py",
                "hunks": [
                    {
                        "header": "@@ -1 +1 @@ def restart_cursor():",
                        "lines": [{"side": "after", "line": 1, "text": "return 10"}],
                    }
                ],
            }
            digest = {
                "number": 2,
                "status": "merged",
                "revision": "a" * 40,
                "date": "2026-01-10",
                "subject": "Changed",
                "files": [changed, {"kind": "test", "path": "tests/test_node.py"}],
                "url": sync.WEB + "/pull/2",
                "diff_url": sync.WEB + "/commit/" + "a" * 40,
                "cited_by": [2],
            }
            (evidence / "routing.json").write_text(json.dumps({"entries": [digest]}))
            stream = {
                "commit": "b" * 40,
                "number": 4,
                "topics": ["routing"],
                "paths": ["src/node.py", "src/unrelated.py"],
                "title": "Recent",
                "date": "2026-02-03",
                "coverage": "unreviewed",
            }
            (evidence / "source-history.json").write_text(
                json.dumps(
                    {"entries": [stream], "source_files": {"src/node.py": ["routing"], "src/unrelated.py": ["gateway"]}}
                )
            )
            results = query.search(root, modules=["router"], source_path="src/node.py")["results"]
            self.assertEqual(
                [(x["number"], x["kind"]) for x in results], [(2, "inspected_diff"), (4, "source_history")]
            )
            self.assertEqual(results[0]["test_paths"], ["tests/test_node.py"])
            self.assertEqual(results[1]["card_coverage"], "unreviewed")
            self.assertEqual(query.search(root, modules=["router"], source_path="src/unrelated.py")["total_matches"], 0)
            self.assertEqual(
                query.search(root, source_path="lib/old_node.py", symbol="restart_cursor")["total_matches"], 1
            )
            self.assertEqual(
                query.search(root, source_path="tests/test_node.py", symbol="restart_cursor")["total_matches"], 0
            )
            self.assertEqual(query.search(root, symbol="start_cursor")["total_matches"], 0)

            # Mechanical backfills have a real source hunk, but are not reviewed cards.
            fresh = dict(digest, number=4, topics=["routing"], cited_by=[], comparison="scoped-first-parent")
            (evidence / "backfill-diffs.json").write_text(json.dumps({"entries": [fresh]}))
            hits = query.search(root, prs=[4], symbol="restart_cursor")["results"]
            self.assertEqual([(h["kind"], h["card_coverage"]) for h in hits], [("backfill_diff", "unreviewed")])
            self.assertEqual(hits[0]["matching_files"][0]["path"], "src/node.py")
            self.assertEqual(hits[0]["test_paths"], [])  # fixture's test was outside this topic's scope

    def test_atlas_paths_respect_topic_language_pr_and_unique_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            history = root / "references/history"
            history.mkdir(parents=True)
            for topic in ["architecture", "routing"]:
                atlas = root / "references/atlas" / topic
                atlas.mkdir(parents=True)
                for lang in ["en", "zh"]:
                    (atlas / f"README.{lang}.md").write_text("Do not index duplicate rendered cards.")
                (history / f"{topic}.md").write_text(
                    f"# {topic}\n## #2: Choice\nCross-ref #7.\n> EN: Discard the previous replay cursor."
                )

            def cli(*args):
                out = io.StringIO()
                with (
                    patch.object(query, "SKILL", root),
                    patch("sys.argv", ["query.py", *args]),
                    contextlib.redirect_stdout(out),
                ):
                    query.main()
                return out.getvalue().splitlines()

            self.assertEqual(
                cli("--list", "--module", "router", "--lang", "en"), ["routing\treferences/atlas/routing/README.en.md"]
            )
            self.assertEqual(
                cli("--paths-only", "--lang", "zh", "--pr", "7", "--limit", "1"),
                ["references/atlas/architecture/README.zh.md"],
            )
            self.assertEqual(
                cli("--paths-only", "--module", "router", "--lang", "both", "--pr", "7"),
                ["references/atlas/routing/README.en.md", "references/atlas/routing/README.zh.md"],
            )
            self.assertEqual(cli("--paths-only", "--module", "router", "--pr", "71"), [])
            self.assertEqual(
                cli("--paths-only", "--lang", "en", "--module", "router", "previous replay cursor"),
                ["references/atlas/routing/README.en.md"],
            )
            self.assertEqual(query.search(root, queries=["duplicate rendered cards"])["total_matches"], 0)

    def test_reuse_pr_finds_the_parent_card_and_its_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            history = root / "references/history"
            history.mkdir(parents=True)
            (history.parent / "coverage.md").write_text("# Coverage\n#335 is indexed.", encoding="utf-8")
            (history / "routing.md").write_text(
                "# Routing\n## #141: Sibling\nsibling keyword\n## #302: Cursor\n"
                f"## Later uses\nconsumer #335: {sync.WEB}/pull/335\n",
                encoding="utf-8",
            )
            hit = query.search(root, prs=[335], limit=1)["results"][0]
            self.assertEqual(hit["title"], "## #302: Cursor")
            self.assertIn("consumer #335", hit["snippet"])
            self.assertEqual(query.search(root, prs=[335], queries=["sibling keyword"])["total_matches"], 0)
            self.assertEqual(query.search(root, prs=[141, 335])["total_matches"], 0)

    def test_pr_lookup_returns_its_case_without_sibling_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            history = root / "references/history"
            history.mkdir(parents=True)
            (history.parent / "coverage.md").write_text("# Coverage\n#25, #250", encoding="utf-8")
            (history / "architecture.md").write_text("# Arch\n## #1: Consumer\nUses #25\n", encoding="utf-8")
            (history / "tools.md").write_text(
                f"# Tools\n## #250：Sibling\nsibling-only {sync.WEB}/pull/250\n## PR #25：Target\n{sync.WEB}/pull/25\n",
                encoding="utf-8",
            )
            hit = query.search(root, prs=[25], limit=1)["results"][0]
            self.assertEqual(hit["title"], "## PR #25：Target")
            self.assertEqual(hit["source"], [f"{sync.WEB}/pull/25"])
            self.assertEqual(query.search(root, prs=[25], queries=["sibling-only"])["total_matches"], 0)

    def test_symptoms_match_one_case_ahead_of_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            history = root / "references/history"
            history.mkdir(parents=True)
            (history.parent / "coverage.md").write_text("# Coverage\nE2BIG")
            (history / "tools.md").write_text("# Tools\n## #316: Editor\nCRLF\n## #325: Transfer\nE2BIG\n")
            self.assertEqual(query.search(root, queries=["e2big"], limit=1)["results"][0]["title"], "## #325: Transfer")
            self.assertEqual(query.search(root, queries=["CRLF", "E2BIG"])["total_matches"], 0)

    def test_gh_retries_read_failure_then_succeeds(self):
        endpoint = sync.API + "/issues/141/comments?per_page=100&page=1"
        responses = [subprocess.CompletedProcess([], 1, b"", b"secret"), subprocess.CompletedProcess([], 0, b"[]", b"")]
        with (
            patch.object(sync.subprocess, "run", side_effect=responses) as run,
            patch.object(sync.time, "sleep") as sleep,
        ):
            self.assertEqual(sync.Collector.gh(endpoint), b"[]")
            self.assertEqual(run.call_count, 2)
            sleep.assert_called_once_with(1)
            for call in run.call_args_list:
                self.assertEqual(call.args[0], ["gh", "api", endpoint])
                self.assertEqual(call.kwargs["timeout"], 120)

    def test_gh_retries_are_bounded_and_errors_redacted(self):
        endpoint = sync.API + "/issues/141/comments?per_page=100&page=1"
        for failure in (
            subprocess.CompletedProcess([], 1, b"secret", b"secret"),
            subprocess.TimeoutExpired("gh", 120, output=b"secret", stderr=b"secret"),
        ):
            with self.subTest(failure=type(failure).__name__):
                with (
                    patch.object(sync.subprocess, "run", side_effect=[failure] * 3) as run,
                    patch.object(sync.time, "sleep") as sleep,
                ):
                    with self.assertRaises(RuntimeError) as caught:
                        sync.Collector.gh(endpoint)
                    self.assertEqual(run.call_count, 3)
                    self.assertEqual([call.args[0] for call in sleep.call_args_list], [1, 2])
                    self.assertIn(endpoint, str(caught.exception))
                    self.assertIn("3 attempts", str(caught.exception))
                    self.assertNotIn("secret", str(caught.exception))

    def test_cli_rejects_personal_copy_before_io(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(sync, "ROOT", root), patch.object(sync, "collect") as collect:
                with (
                    patch("sys.argv", ["sync_history.py", "--list-only"]),
                    contextlib.redirect_stderr(io.StringIO()) as err,
                ):
                    with self.assertRaises(SystemExit) as exit_error:
                        sync.main()
                self.assertEqual(exit_error.exception.code, 2)
                self.assertIn("repository checkout", err.getvalue())
                collect.assert_not_called()
                self.assertEqual(list(root.iterdir()), [])
            (root / "uni_agent").mkdir()
            with self.assertRaises(ValueError):
                sync.require_checkout(root)
            (root / "pyproject.toml").write_text("[project]\nname='uni-agent'\n")
            sync.require_checkout(root)

    def test_conflicting_modes_rejected_before_io(self):
        with patch.object(sync, "collect") as collect:
            with (
                patch("sys.argv", ["sync_history.py", "--list-only", "--prs", "1"]),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                with self.assertRaises(SystemExit) as exit_error:
                    sync.main()
            self.assertEqual(exit_error.exception.code, 2)
            collect.assert_not_called()
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "snapshot"
            with self.assertRaises(ValueError):
                sync.collect(cache, prs=[1], list_only=True)
            self.assertFalse(cache.exists())

    def test_full_page_continues_and_failed_page_preserves_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = root / "index.json"
            index.write_text("old-index")
            calls = []

            def runner(endpoint):
                calls.append(endpoint)
                if endpoint.endswith("&page=1"):
                    return json.dumps([row(i) for i in range(1, 101)]).encode()
                raise RuntimeError("network failed")

            with self.assertRaises(RuntimeError):
                sync.collect(root / "failed", index, runner=runner)
            self.assertEqual(index.read_text(), "old-index")
            manifest = json.loads((root / "failed/manifest.json").read_text())
            self.assertFalse(manifest["complete"])
            self.assertEqual(len(manifest["pages"]), 1)
            self.assertEqual(len(manifest["errors"]), 1)
            self.assertIn("page=2", calls[-1])

    def test_full_page_then_short_page_completes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls = []

            def runner(endpoint):
                calls.append(endpoint)
                values = [row(i) for i in range(1, 101)] if endpoint.endswith("&page=1") else [row(101)]
                return json.dumps(values).encode()

            data = sync.collect(root / "snapshot", root / "index.json", runner=runner)
            self.assertEqual(len(data["pull_requests"]), 101)
            self.assertEqual(len(calls), 2)

    def test_selected_details_do_not_replace_full_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def runner(endpoint):
                if "/pulls?" in endpoint:
                    return json.dumps([row(1), row(2)]).encode()
                if endpoint.endswith("/pulls/1"):
                    return json.dumps(row(1)).encode()
                return b"[]"

            data = sync.collect(root / "snapshot", root / "index.json", prs=[1], runner=runner)
            self.assertEqual([r["number"] for r in data["pull_requests"]], [1, 2])
            self.assertEqual(len(json.loads((root / "snapshot/manifest.json").read_text())["pages"]), 6)

    def test_query_and_filter_and_truncation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            refs = root / "references/modules"
            refs.mkdir(parents=True)
            (refs / "sandbox.md").write_text("# sandbox\nUnicode 中文 timeout\n" + "x" * 600, encoding="utf-8")
            (refs / "tools.md").write_text("# tools\nUnicode timeout")
            result = query.search(root, queries=["Unicode", "timeout"], limit=1)
            self.assertEqual(result["total_matches"], 2)
            self.assertTrue(result["truncated"])
            self.assertEqual(query.search(root, queries=["Unicode", "missing"])["total_matches"], 0)
            self.assertEqual(query.search(root, modules=["sandbox"], queries=["中文"])["total_matches"], 1)

    def test_document_priority_aliases_and_no_absolute_path_matches(self):
        with tempfile.TemporaryDirectory(prefix="username-secret-") as tmp:
            root = Path(tmp)
            modules = root / "references/modules"
            modules.mkdir(parents=True)
            for name in ("agent-integration", "routing", "architecture", "gateway-trajectory"):
                (modules / f"{name}.md").write_text("# Shared knowledge", encoding="utf-8")
            index = root / "references/history/pr-index.json"
            index.parent.mkdir()
            index.write_text(
                json.dumps(
                    {
                        "pull_requests": [
                            {
                                "number": 1,
                                "title": "Shared metadata",
                                "url": sync.WEB + "/pull/1",
                                "modules": ["agents"],
                            }
                        ]
                    }
                )
            )
            limited = query.search(root, queries=["Shared"], limit=1)
            self.assertEqual(limited["results"][0]["kind"], "document")
            self.assertTrue(limited["truncated"])
            full = query.search(root, queries=["Shared"])
            self.assertEqual(full["results"][-1]["kind"], "pr_metadata")
            self.assertEqual([x["path"] for x in full["results"][:-1]], sorted(x["path"] for x in full["results"][:-1]))
            for alias, expected in (
                ("agents", "agent-integration"),
                ("router", "routing"),
                ("training", "architecture"),
            ):
                result = query.search(root, modules=[alias])
                self.assertTrue(any(expected in item["path"] for item in result["results"]))
            self.assertEqual(query.search(root, modules=[root.name])["total_matches"], 0)
            self.assertEqual(query.search(root, modules=["training", "gateway"])["total_matches"], 1)

    def test_strict_evidence_pins_pr_endpoint_record_and_comment_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            skill = repo / "skills/knowledge"
            index = skill / "references/history/pr-index.json"
            cache = repo / ".cache/uni-agent-knowledge/snapshot"
            valid = f"{sync.WEB}/pull/1#issuecomment-23"
            invented = f"{sync.WEB}/pull/1#issuecomment-24"
            wrong_pr = f"{sync.WEB}/pull/2#issuecomment-23"

            def runner(endpoint):
                if "/pulls?" in endpoint:
                    return json.dumps([row(1), row(2), row(3)]).encode()
                if "/issues/1/comments?" in endpoint:
                    return json.dumps(
                        [{"id": 23, "html_url": valid, "body": invented}, {"id": 23, "html_url": wrong_pr}]
                    ).encode()
                if endpoint.endswith(("/pulls/1", "/pulls/2")):
                    return b"{}"
                return b"[]"

            sync.collect(cache, index, prs=[1, 2], runner=runner)
            card = index.parent / "sample.md"
            card.write_text(valid)
            result = verify.validate(skill, repo, require_history_evidence=True)
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["history_anchors_verified"], 1)
            for url in (invented, wrong_pr, f"{sync.WEB}/pull/3"):
                with self.subTest(url=url):
                    card.write_text(url)
                    self.assertFalse(verify.validate(skill, repo, require_history_evidence=True)["ok"])
            card.write_text(valid)
            cache.rename(cache.with_name("detached"))
            self.assertTrue(verify.validate(skill, repo)["ok"])
            self.assertFalse(verify.validate(skill, repo, require_history_evidence=True)["ok"])

    def test_source_and_snapshot_hash_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            skill = repo / "skills/knowledge"
            index = skill / "references/history/pr-index.json"
            cache = repo / ".cache/uni-agent-knowledge/snapshot"
            sync.collect(cache, index, runner=lambda _: json.dumps([row(1)]).encode())
            card = skill / "references/history/pr-1.md"
            card.write_text(f"# Case\nSource: {sync.WEB}/pull/1\n")
            self.assertTrue(verify.validate(skill, repo)["ok"])
            (cache / "pulls-0001.json").write_text("tampered")
            result = verify.validate(skill, repo)
            self.assertTrue(any("hash mismatch" in x for x in result["errors"]))
            data = json.loads(index.read_text())
            data["pull_requests"][0]["url"] = "https://example.com/pull/1"
            index.write_text(json.dumps(data))
            card.write_text("# Case without source")
            result = verify.validate(skill, repo)
            self.assertTrue(any("Noncanonical" in x for x in result["errors"]))
            self.assertTrue(any("missing official" in x for x in result["errors"]))

    def test_sibling_or_heading_citation_cannot_supply_a_cards_own_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            skill = repo / "skills/knowledge"
            history = skill / "references/history"
            sync.collect(
                repo / ".cache/uni-agent-knowledge/snapshot",
                history / "pr-index.json",
                list_only=True,
                runner=lambda _: json.dumps([row(3), row(30)]).encode(),
            )
            topic = history / "routing.md"
            topic.write_text(
                f"## #30: Older\n{sync.WEB}/pull/30\nLater: {sync.WEB}/pull/3\n"
                f"## PR #3: Title ({sync.WEB}/pull/3)\nEarlier: {sync.WEB}/pull/30\n"
            )
            result = verify.validate(skill, repo)
            self.assertFalse(result["ok"])
            self.assertTrue(any("own PR source" in msg and "#3 " in msg for msg in result["errors"]))
            self.assertEqual((result["cards_checked"], result["card_sections_checked"]), (1, 2))
            with topic.open("a") as out:
                out.write(f"Source: [merged PR]({sync.WEB}/pull/3)\n")
            self.assertTrue(verify.validate(skill, repo)["ok"])


if __name__ == "__main__":
    unittest.main()
