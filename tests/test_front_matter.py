import tempfile
import unittest
from pathlib import Path

import ebooklib.epub as epub
import pymupdf

from app.documents import extract_segments

BODY_PARA = (
    "The telescope mirrors opened above the desert and the night air settled around the observatory. "
    "Astronomers waited for the first clear image of the distant star field. "
    "Every instrument reported stable temperatures and calm winds throughout the long night."
)


class TestPdfFrontMatter(unittest.TestCase):
    def _make_pdf(self, pages: list[str]) -> Path:
        doc = pymupdf.open()
        for txt in pages:
            page = doc.new_page()
            page.insert_text((50, 60), txt, fontsize=11)
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        p = Path(td.name) / "book.pdf"
        doc.save(str(p))
        doc.close()
        return p

    def test_skips_title_copyright_toc_dedication(self):
        toc = "\n".join(f"Chapter {i} {'.' * 20} {i * 20}" for i in range(1, 12))
        p = self._make_pdf([
            "Five Billion Years of Test Book\nA Science Story",
            "Copyright © 2024 Test Press. All rights reserved. ISBN 978-1-2345-6789-0.",
            "Contents\n" + toc,
            "To Mike and Pam, with love.",
            "Chapter 1\n\n" + BODY_PARA + "\n\n" + BODY_PARA,
        ])
        segs, meta = extract_segments(p, ".pdf", skip_front_matter=True)
        self.assertEqual(meta["from"], 5)
        self.assertEqual(meta["front_matter_skipped"], 4)
        self.assertTrue(all(s["page"] >= 5 for s in segs))
        self.assertFalse(any("ISBN" in s["text"] or "To Mike" in s["text"] for s in segs))

    def test_opt_out_and_manual_start_win(self):
        p = self._make_pdf([
            "Title Page Only",
            "Copyright © 2024 Test Press. All rights reserved.",
            "Chapter 1\n\n" + BODY_PARA + "\n\n" + BODY_PARA,
        ])
        segs_off, meta_off = extract_segments(p, ".pdf", skip_front_matter=False)
        self.assertEqual(meta_off["from"], 1)
        self.assertEqual(meta_off["front_matter_skipped"], 0)
        self.assertTrue(any(s["page"] == 1 for s in segs_off))
        _, meta_manual = extract_segments(p, ".pdf", start_page=2, skip_front_matter=True)
        self.assertEqual(meta_manual["from"], 2)

    def test_does_not_skip_book_starting_at_chapter_1(self):
        p = self._make_pdf([
            "Chapter 1: The Lighthouse\n\n" + BODY_PARA + "\n\n" + BODY_PARA,
            "Chapter 2: The Signal\n\n" + BODY_PARA + "\n\n" + BODY_PARA,
        ])
        _, meta = extract_segments(p, ".pdf", skip_front_matter=True)
        self.assertEqual(meta["from"], 1)
        self.assertEqual(meta["front_matter_skipped"], 0)


class TestEpubFrontMatter(unittest.TestCase):
    def _make_epub(self, guide: list | None) -> Path:
        b = epub.EpubBook()
        b.set_identifier("test-fm-1")
        b.set_title("Front Matter Test")
        b.set_language("en")
        b.add_author("Test Author")
        items = []
        specs = [
            ("copy.xhtml", "<h1>Credits</h1>" + "".join(f"<p>Published by Test Press, copyright {2020 + i}, all rights reserved, ISBN 978-0-00-00000-{i}.</p>" for i in range(6))),
            ("ded.xhtml", "<p>To Mike and Pam, and all those with the courage to keep looking up at the night sky.</p>"),
            ("prologue.xhtml", "<p>" + BODY_PARA + "</p><p>" + BODY_PARA + "</p>"),
            ("ch1.xhtml", "<h1>Chapter 1</h1><p>" + BODY_PARA + "</p><p>" + BODY_PARA + "</p>"),
        ]
        for fn, html in specs:
            it = epub.EpubHtml(title=fn, file_name=fn, lang="en")
            it.content = f"<html><body>{html}</body></html>"
            b.add_item(it)
            items.append(it)
        b.add_item(epub.EpubNav())
        b.spine = ["nav"] + items
        b.toc = items
        if guide is not None:
            b.guide = guide
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        p = Path(td.name) / "book.epub"
        epub.write_epub(str(p), b)
        return p

    def test_guide_landmark_start_skips_front_matter(self):
        p = self._make_epub([{"href": "prologue.xhtml", "title": "Start", "type": "text"}])
        segs, meta = extract_segments(p, ".epub", skip_front_matter=True)
        self.assertEqual(meta["from"], 3)
        self.assertEqual(meta["front_matter_skipped"], 2)
        self.assertFalse(any("Published by" in s["text"] or "To Mike and Pam" in s["text"] for s in segs))

    def test_heuristic_fallback_without_guide(self):
        p = self._make_epub([])
        segs, meta = extract_segments(p, ".epub", skip_front_matter=True)
        self.assertGreaterEqual(meta["from"], 3)
        self.assertFalse(any("Published by" in s["text"] or "To Mike and Pam" in s["text"] for s in segs))


if __name__ == "__main__":
    unittest.main()
