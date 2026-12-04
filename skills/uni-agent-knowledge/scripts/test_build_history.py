"""Verify evidence boundaries with local trees and captured PR responses; no GitHub calls."""

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import build_history as build


class HistoryBuildTests(unittest.TestCase):
    def test_tree_diff_rename_binary_and_hunk_coordinates(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)

            def git(*args):
                return subprocess.check_output(["git", "-c", "core.autocrlf=false", "-C", d, *args]).decode().strip()

            git("init", "-q")
            (root / "a.txt").write_bytes(b"same file\n")
            (root / "blob.bin").write_bytes(b"\x00abc")
            (root / "tool.py").write_bytes(b"one\ntwo\n")
            git("add", ".")
            old = git("write-tree")
            (root / "a.txt").rename(root / "new name.txt")
            (root / "blob.bin").write_bytes(b"\x00def")
            (root / "tool.py").write_bytes(b"one\nthree\n")
            git("add", "-A")
            new = git("write-tree")
            changes = {f["path"]: f for f in build.git_inventory(root, old, new)}
            self.assertEqual(changes["new name.txt"]["previous_path"], "a.txt")
            self.assertEqual(changes["new name.txt"]["status"], "renamed")
            self.assertIsNone(changes["blob.bin"]["additions"])
            diff = git("diff", old, new, "--", "tool.py")
            self.assertEqual(
                build.excerpts(diff)[0]["lines"],
                [
                    {"side": "before", "line": 2, "text": "two"},
                    {"side": "after", "line": 2, "text": "three"},
                ],
            )

    def test_closed_proposal_uses_head_and_discloses_unavailable_or_partial_patch(self):
        source = Mock()
        source.read.return_value = {
            "number": 64,
            "html_url": f"{build.WEB}/pull/64",
            "state": "closed",
            "head": {"sha": "1" * 40},
            "base": {"sha": "2" * 40},
            "merge_commit_sha": "f" * 40,
            "merged_at": None,
            "closed_at": "2026-03-01T12:00:00Z",
            "title": "A proposal",
            "changed_files": 2,
        }
        source.proposal_files.return_value = [
            {
                "filename": "uni_agent/sample.py",
                "status": "modified",
                "additions": 9,
                "deletions": 0,
                "patch": "@@ -0,0 +1,1 @@\n+some_result = 1",
            },
            {"filename": "image.png", "status": "added", "additions": 0, "deletions": 0},
        ]
        row = build.entry(None, source, 64)
        self.assertEqual(row["revision"], "1" * 40)
        self.assertEqual(row["status"], "closed-unmerged")
        one, two = row["files"]
        self.assertEqual(one["patch_coverage"], "not-supplied")
        self.assertEqual(two["patch_coverage"], "partial")
        self.assertEqual(two["hunks"][0]["lines"][0]["line"], 1)
        self.assertEqual(row["diff_url"], f"{build.WEB}/pull/64/files")

    def test_check_refuses_tampering_and_stale_extra_topic(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            docs = {"test.json": {"topic": "test"}}
            build.write_or_check(out, docs, False)
            build.write_or_check(out, docs, True)
            (out / "test.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "differs"):
                build.write_or_check(out, docs, True)
            (out / "obsolete.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "stale"):
                build.write_or_check(out, docs, True)

    def test_partial_rebased_tip_is_not_accepted_as_whole_pr(self):
        rows = [build.file_row("one.py", "modified", 1, 2)]
        api = [{"filename": "one.py", "status": "modified", "additions": 2, "deletions": 3}]
        with self.assertRaisesRegex(ValueError, "does not match"):
            build.verify_merged_inventory(rows, api)

    def test_discovery_preserves_only_scoped_first_parent_changes_and_ignores_curated(self):
        git = Mock(return_value=(("0" * 40) + "\n").encode())
        full = [build.file_row("outside.py", "modified", 1, 2), build.file_row("source.py", "modified", 1, 2)]
        known = {"number": 1, "commit": "1" * 40}
        new = {
            "number": 2,
            "commit": "2" * 40,
            "paths": ["source.py"],
            "title": "fix behaviour (#2)",
            "date": "2026-05-02",
            "topics": ["gateway"],
        }
        d = {
            "repository": build.REPO,
            "revision": "3" * 40,
            "source_files": {"source.py": ["gateway"]},
            "entries": [known, new],
        }
        with (
            patch.object(build, "git", git),
            patch.object(build, "git_inventory", return_value=full),
            patch.object(build, "git_samples") as sample,
        ):
            result = build.backfill(None, d, {1})["entries"]
        self.assertEqual([r["number"] for r in result], [2])
        self.assertEqual(result[0]["coverage"], "unreviewed")
        self.assertEqual([f["path"] for f in result[0]["files"]], ["source.py"])
        self.assertEqual(sample.call_args.kwargs, {"file_limit": 1, "hunk_limit": 1})
