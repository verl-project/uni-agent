"""Exercise the shipped Markdown-only library without a downloaded API snapshot."""

import tempfile
import unittest
from pathlib import Path

import verify


class PortableVerificationTests(unittest.TestCase):
    def test_distributed_cards_do_not_need_json_but_strict_provenance_does(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            root = repo / "skills/knowledge"
            history = root / "references/history"
            history.mkdir(parents=True)
            (history / "routing.md").write_text(f"## #302: Cursor\n[Origin]({verify.OFFICIAL}/pull/302)\n")
            result = verify.validate(root, repo)
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["card_sections_checked"], 1)
            self.assertIsNone(result["indexed_prs"])
            self.assertFalse(result["api_snapshot_verified"])
            self.assertIsNone(result["history_anchors_verified"])
            strict = verify.validate(root, repo, require_history_evidence=True)
            self.assertFalse(strict["ok"])
            self.assertIn("sync_history.py --cited-prs", " ".join(strict["errors"]))

    def test_offline_verification_rejects_unbacked_duplicate_cards_and_broken_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            root = repo / "skills/knowledge"
            history = root / "references/history"
            history.mkdir(parents=True)
            (history / "a.md").write_text(f"## #2: first owner\n[Source]({verify.OFFICIAL}/pull/2)\n")
            (history / "b.md").write_text(
                f"## #2: duplicate\n[Other]({verify.OFFICIAL}/pull/20)\n"
                "[Unknown file](absent.md) [Unknown card](a.md#pr-99)\n"
            )
            errors = "\n".join(verify.validate(root, repo)["errors"])
            for expected in [
                "Duplicate primary card #2",
                "missing own PR source",
                "Missing reference",
                "Missing card anchor",
            ]:
                self.assertIn(expected, errors)
