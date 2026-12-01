"""A timeline's path-filter topic is not necessarily the owner of its decision."""

import tempfile
import unittest
from pathlib import Path

import render_history as hist


class TopicLinkTests(unittest.TestCase):
    def test_links_to_primary_and_citing_cards_in_both_languages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "history"
            folder.mkdir()
            for topic, n in [("tools", 325), ("sandbox", 235)]:
                (folder / f"{topic}.md").write_text(f"## #{n} test\n\n中文说明\n\n> EN: English summary\n", "utf8")
            touched = [
                dict(
                    number=325,
                    date="2026-11-17",
                    title="file write",
                    topics=["tools", "sandbox"],
                    coverage="primary",
                    cards=[325, 235],
                    paths=["shared.py", "tools_only.py"],
                ),
                dict(
                    number=335,
                    date="2026-11-19",
                    title="reuse",
                    topics=["sandbox"],
                    coverage="reference",
                    cards=[325],
                    paths=["shared.py"],
                ),
            ]
            source = {
                "entries": touched,
                "source_files": {"shared.py": ["tools", "sandbox"], "tools_only.py": ["tools"]},
                "revision": "a" * 40,
            }
            watch = {"entries": [], "as_of": "2026-11-20"}
            for lang in ("en", "zh"):
                pages = {}
                for topic, n in [("tools", 325), ("sandbox", 235)]:
                    detail = {
                        "entries": [
                            dict(
                                number=n,
                                role="primary",
                                date="2026-11-17",
                                url="https://example.invalid/pr",
                                diff_url="https://example.invalid/diff",
                                files=[],
                                subject="example",
                                status="merged",
                            )
                        ]
                    }
                    pages[topic] = hist.render(root, topic, lang, source, watch, detail)
                sandbox = pages["sandbox"]
                self.assertNotIn(".json)", sandbox)
                row = next(line for line in sandbox.splitlines() if line.startswith("| ") and "[#325](" in line)
                self.assertTrue(row.endswith("| `shared.py` |"), row)
                tool_row = next(
                    line for line in pages["tools"].splitlines() if line.startswith("| ") and "[#325](" in line
                )
                self.assertTrue(tool_row.endswith("| `shared.py`, `tools_only.py` |"), tool_row)
                for num, target in [(325, "tools"), (235, "sandbox")]:
                    self.assertIn(f"../{target}/README.{lang}.md#pr-{num}", sandbox)
                    self.assertIn(f'<a name="pr-{num}"></a>', pages[target])
                self.assertTrue(
                    any(
                        f"../tools/README.{lang}.md#pr-325" in line for line in sandbox.splitlines() if "[#335]" in line
                    )
                )
                if lang == "en":
                    self.assertIn("1 primary card.", sandbox)
                    self.assertNotIn("1 primary cards.", sandbox)


if __name__ == "__main__":
    unittest.main()
