import unittest
from pathlib import Path
import tempfile

from app.documents import clean_inline, extract_segments, markdown_to_blocks
from app.language import needs_translation


class TestLanguageDetection(unittest.TestCase):
    def test_english_needs_translation(self):
        text = "The lighthouse stood above the sea and the fishermen knew its light."
        self.assertTrue(needs_translation(text, "auto"))

    def test_portuguese_skips_translation(self):
        text = "O farol estava sobre o mar e os pescadores conheciam aquela luz para todos."
        self.assertFalse(needs_translation(text, "auto"))

    def test_forced_modes(self):
        self.assertFalse(needs_translation("Hello world from the harbor.", "pt"))
        self.assertTrue(needs_translation("Olá, tudo bem com você hoje?", "en"))


class TestMarkdownCleaning(unittest.TestCase):
    def test_inline_markdown_stripped(self):
        self.assertEqual(clean_inline("**Bold** and *italic* with [link](https://x.y)"), "Bold and italic with link")

    def test_headings_become_own_segments(self):
        blocks = markdown_to_blocks("# Chapter One\n\nFirst sentence of the story. Second sentence follows along nicely here.")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "book.md"
            p.write_text("# Chapter One\n\nFirst sentence of the story. Second sentence follows along nicely here.\n", encoding="utf-8")
            segs, meta = extract_segments(p, ".md")
        self.assertEqual(segs[0]["is_heading"], True)
        self.assertEqual(segs[0]["chapter"], "Chapter One")
        self.assertFalse(segs[1]["is_heading"])
        self.assertEqual(segs[1]["chapter"], "Chapter One")


if __name__ == "__main__":
    unittest.main()
