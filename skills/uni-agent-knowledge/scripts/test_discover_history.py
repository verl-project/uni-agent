"""Check that history discovery follows owned files and does not invent PR relationships."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import discover_history as history


class DiscoveryTests(unittest.TestCase):
    def test_first_parent_merge_and_cross_topic_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            skill = repo / "skills/kb"
            ref = skill / "references"
            docs = ref / "history"
            docs.mkdir(parents=True)
            source = repo / "runtime.py"
            source.write_text("old\n", "utf8")

            def git(*args):
                return (
                    subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.DEVNULL).decode().strip()
                )

            git("init", "-b", "main")
            git("config", "user.name", "Fixture")
            git("config", "user.email", "fixture@example.invalid")
            git("config", "commit.gpgsign", "false")
            git("add", "runtime.py")
            git("commit", "-m", "bootstrap mentions #45 but has no PR identity")
            git("checkout", "-b", "topic")
            source.write_text("new\n", "utf8")
            git("add", "runtime.py")
            git("commit", "-m", "work on a side branch (#800)")
            git("checkout", "main")
            git("merge", "--no-ff", "topic", "-m", "Merge pull request #17 from owner/topic")
            (repo / "docs.md").write_text("runtime update", "utf8")
            git("add", "docs.md")
            git("commit", "-m", "runtime update (#99)")
            rev = git("rev-parse", "HEAD")
            (ref / "source-scope.json").write_text(
                json.dumps(
                    {
                        "revision": rev,
                        "repository": history.OFFICIAL,
                        "topics": {
                            "a": {"paths": ["runtime.py"], "watch_terms": ["runtime"]},
                            "b": {"paths": ["runtime.py"], "watch_terms": ["router"]},
                        },
                    }
                ),
                "utf8",
            )
            (docs / "pr-index.json").write_text(
                json.dumps(
                    {"repository": history.OFFICIAL, "complete": True, "captured_at": "time", "pull_requests": []}
                ),
                "utf8",
            )
            (docs / "a.md").write_text(
                "## #3: Primary\n[an actual later use](https://github.com/verl-project/uni-agent/pull/17)", "utf8"
            )
            timeline = history.build(skill)["source-history.json"]
            self.assertEqual(timeline["source_files"], {"runtime.py": ["a", "b"]})
            self.assertEqual(
                [(r["number"], r["coverage"], r["cards"]) for r in timeline["entries"]], [(17, "reference", [3])]
            )
            self.assertEqual(
                [r["title"] for r in timeline["unattributed_commits"]],
                ["bootstrap mentions #45 but has no PR identity"],
            )
            self.assertEqual(json.loads(history.render(timeline)), timeline)

    def test_open_title_watch_is_separate_from_merged_evidence(self):
        def row(n, title, state="open", merged_at=None):
            return dict(
                number=n,
                title=title,
                state=state,
                merged_at=merged_at,
                url=f"https://github.com/{history.OFFICIAL}/pull/{n}",
            )

        data = {
            "repository": history.OFFICIAL,
            "complete": True,
            "captured_at": "2026-11-20",
            "pull_requests": [
                row(1, "[router] move cursor"),
                row(2, "not ci: closed", "closed"),
                row(3, "fix antique circuitry"),
                row(4, "[router] landed", "closed", "date"),
            ],
        }
        view = history.watch(data, {"routing": {"watch_terms": ["router", "CI"]}})
        self.assertEqual([r["number"] for r in view["entries"]], [1])
        self.assertEqual(view["entries"][0]["matched_terms"], {"routing": ["router"]})
        self.assertEqual(view["as_of"], "2026-11-20")

    def test_missing_or_duplicate_scoped_path_fails(self):
        for paths in (["no_file"], ["a.py", "a.py"]):
            with self.subTest(paths=paths), self.assertRaises(ValueError):
                history.scope_paths({"topic": {"paths": paths}}, {"a.py"})


if __name__ == "__main__":
    unittest.main()
