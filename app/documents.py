"""Document ingestion: PDF -> layout-aware Markdown (pymupdf4llm), native EPUB, MD and TXT.

Produces clean sentence-aligned segments with separate chapter-heading segments
(so headings are narrated cleanly, get longer pauses, and never glue onto body text).
"""

import re
from pathlib import Path

import ebooklib
import ebooklib.epub as epub
import pymupdf
import pymupdf4llm
from bs4 import BeautifulSoup

SUPPORTED_EXTS = {".pdf", ".epub", ".md", ".markdown", ".txt"}

CHAPTER_RE = re.compile(
    r"^\s*(cap[ií]tulo|chapter|parte|part|livro|book)\s+([0-9IVXLC]+|um|uma|one)\b[^\n]{0,90}$",
    re.IGNORECASE,
)

IMG_MD_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)")
LINK_MD_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")


def clean_inline(text: str) -> str:
    text = IMG_MD_RE.sub(" ", text)
    text = LINK_MD_RE.sub(r"\1", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"__(.+?)__", r"\1", text)
    text = re.sub(r"(?<!\w)\*([^*]+?)\*(?!\w)", r"\1", text)
    text = text.replace("`", "")
    text = re.sub(r"\s+", " ", text)
    return text.strip(" #\t\r\n")


def clean_heading_text(text: str) -> str:
    text = clean_inline(text)
    if not text:
        return ""
    if not text.endswith((".", "!", "?")):
        text += "."
    return text


def markdown_to_blocks(md_text: str) -> list[dict]:
    md_text = md_text.replace("\r\n", "\n").replace("\r", "\n")
    blocks = []
    para_lines: list[str] = []

    def flush_para():
        nonlocal para_lines
        if para_lines:
            joined = "\n".join(para_lines)
            joined = re.sub(r"([A-Za-zÀ-ÖØ-öø-ÿ])-\n([a-zà-öø-ÿ])", r"\1\2", joined)
            joined = " ".join(joined.split())
            text = clean_inline(joined)
            if text and len(text) > 1:
                blocks.append({"kind": "body", "text": text})
            para_lines = []

    for raw_line in md_text.split("\n"):
        line = raw_line.rstrip()
        m = re.match(r"^(#{1,6})\s+(.*)$", line.strip())
        if m:
            flush_para()
            title = clean_heading_text(m.group(2))
            if title and not re.fullmatch(r"\d+\.", title):
                blocks.append({"kind": "heading", "text": title})
            continue
        if not line.strip():
            flush_para()
            continue
        bullet = re.match(r"^[-*•+]\s+(.*)$", line.strip())
        if bullet:
            flush_para()
            b = clean_inline(bullet.group(1))
            if b:
                if not b.endswith((".", "!", "?", ";")):
                    b += "."
                blocks.append({"kind": "body", "text": b})
            continue
        if re.fullmatch(r"\s*\d{1,4}\s*", line):
            flush_para()
            continue
        para_lines.append(line)

    flush_para()
    return blocks


def _chunk_body_text(text: str, target_words: int, max_words: int, max_chars: int) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?…])\s+", text)
    buckets = []
    cur = ""

    def flush_cur():
        nonlocal cur
        if cur:
            buckets.append(cur)
            cur = ""

    for s in sentences:
        s = s.strip()
        if not s:
            continue
        parts = []
        if len(s.split()) > max_words:
            words = s.split()
            piece = []
            for w in words:
                piece.append(w)
                if len(piece) >= max_words or (len(piece) >= 30 and w.endswith(",")):
                    parts.append(" ".join(piece))
                    piece = []
            if piece:
                if len(piece) < 8 and parts:
                    parts[-1] += " " + " ".join(piece)
                else:
                    parts.append(" ".join(piece))
        else:
            parts = [s]

        for part in parts:
            candidate = (cur + " " + part).strip() if cur else part
            if cur and (len(candidate.split()) > target_words or len(candidate) > max_chars):
                flush_cur()
                cur = part
            else:
                cur = candidate
            if len(cur.split()) >= target_words * 0.85:
                flush_cur()
    flush_cur()
    return [b for b in buckets if b]


def blocks_to_segments(blocks: list[dict], page_num: int, unit_label: str, target_words: int, max_words: int, max_chars: int) -> list[dict]:
    segments = []
    current_chapter = None
    pending_tiny = ""

    for b in blocks:
        if b["kind"] == "heading":
            title = b["text"]
            spoken = title[:-1] if title.endswith(".") else title
            current_chapter = spoken[:110]
            segments.append({
                "page": page_num,
                "unit_label": unit_label,
                "chapter": current_chapter,
                "text": title,
                "is_heading": True,
                "para_break_before": True,
            })
            continue

        if CHAPTER_RE.match(b["text"]) and len(b["text"]) < 95:
            title = clean_heading_text(b["text"])
            current_chapter = title[:-1]
            segments.append({
                "page": page_num,
                "unit_label": unit_label,
                "chapter": current_chapter,
                "text": title,
                "is_heading": True,
                "para_break_before": True,
            })
            continue

        para_text = (pending_tiny + " " + b["text"]).strip() if pending_tiny else b["text"]
        pending_tiny = ""
        if len(para_text.split()) < 10:
            # Keep very short lines merged with the next paragraph instead of tiny segments.
            pending_tiny = para_text
            continue
        chunks = _chunk_body_text(para_text, target_words, max_words, max_chars)
        for i, ch in enumerate(chunks):
            segments.append({
                "page": page_num,
                "unit_label": unit_label,
                "chapter": current_chapter,
                "text": ch,
                "is_heading": False,
                "para_break_before": i == 0,
            })

    if pending_tiny:
        if segments and not segments[-1]["is_heading"] and len(pending_tiny.split()) < 10:
            segments[-1]["text"] += " " + pending_tiny
        else:
            segments.append({
                "page": page_num,
                "unit_label": unit_label,
                "chapter": current_chapter,
                "text": pending_tiny,
                "is_heading": False,
                "para_break_before": True,
            })
    return segments


def _pdf_to_segments(path: Path, start_page: int | None, end_page: int | None, tw: int, mw: int, mc: int):
    with pymupdf.open(str(path)) as doc:
        total_pages = doc.page_count
    s = max(1, start_page or 1)
    e = min(total_pages, end_page or total_pages)
    if s > e:
        raise ValueError(f"Intervalo de páginas inválido ({s}-{e}) para PDF com {total_pages} páginas.")
    zero_based_pages = list(range(s - 1, e))
    chunks = pymupdf4llm.to_markdown(str(path), pages=zero_based_pages, page_chunks=True, write_images=False)
    segments = []
    for ch in chunks:
        pno = int(ch.get("metadata", {}).get("page_number", s + len(segments)))
        md_text = ch.get("text", "") or ""
        blocks = markdown_to_blocks(md_text)
        segments.extend(blocks_to_segments(blocks, pno, "página", tw, mw, mc))
    return segments, {"total_units": total_pages, "from": s, "to": e, "unit_label": "página"}


SKIP_EPUB_CLASS_RE = re.compile(r"toc|contents|index|biblio|footnote-ref", re.IGNORECASE)
CHAPTER_TITLE_CLASS_RE = re.compile(r"chapter.*title|title.*chapter|chaptertitle|chapter-title|^title$|booktitle", re.IGNORECASE)


def _epub_doc_blocks(item) -> list[dict]:
    soup = BeautifulSoup(item.get_body_content(), "lxml")
    for tag in soup(["script", "style", "nav", "noscript"]):
        tag.decompose()

    # Identify TOC-like items before decomposing anything else.
    filename = (item.file_name or "").lower()
    if re.search(r"(^|[/_.\-])(toc|nav)([/_.\-]|$)", filename):
        return []

    blocks = []
    last_text = None
    for tag in soup.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
        # Skip nested p inside li to avoid duplicate text
        if tag.name == "p" and tag.find_parent("li") is not None:
            continue
        cls = " ".join(tag.get("class") or [])
        if SKIP_EPUB_CLASS_RE.search(cls):
            continue
        # Drop-cap safe: default get_text() joins inline spans without injecting spaces
        raw = tag.get_text(strip=False)
        raw = re.sub(r"\s+", " ", raw).strip()
        if not raw:
            continue
        if tag.name in ("h1", "h2", "h3", "h4") or (tag.name in ("p", "div") and CHAPTER_TITLE_CLASS_RE.search(cls) and len(raw) < 140):
            text = clean_heading_text(raw)
            b = {"kind": "heading", "text": text} if text else None
        else:
            cleaned = clean_inline(raw)
            b = {"kind": "body", "text": cleaned} if cleaned else None
        if b and b["text"] and b["text"] != last_text:
            blocks.append(b)
            last_text = b["text"]

    # Drop pure TOC sections (many short heading-like lines that point to chapters)
    if len(blocks) >= 8 and sum(1 for b in blocks if len(b["text"].split()) <= 8) / len(blocks) > 0.7:
        short_hits = sum(1 for b in blocks if re.match(r"^(chapter|cap[ií]tulo)\b", b["text"], re.I))
        if short_hits >= 2 or any("contents" in " ".join(getattr(item, "properties", []) or []) for _ in [1]):
            return []
    return blocks


def _epub_to_segments(path: Path, tw: int, mw: int, mc: int, start_page: int | None, end_page: int | None):
    book = epub.read_epub(str(path))
    docs_blocks = []
    for idref, _ in book.spine:
        item = book.get_item_with_id(idref)
        if item is None or item.get_type() != ebooklib.ITEM_DOCUMENT:
            continue
        if isinstance(item, (epub.EpubNav, epub.EpubNcx)):
            continue
        blocks = _epub_doc_blocks(item)
        if blocks:
            docs_blocks.append(blocks)

    total = len(docs_blocks)
    s = max(1, start_page or 1)
    e = min(total, end_page or total)
    if s > e:
        raise ValueError(f"Intervalo de seções inválido ({s}-{e}) para EPUB com {total} seções narráveis.")

    segments = []
    for doc_num in range(s, e + 1):
        blocks = docs_blocks[doc_num - 1]
        page_num = doc_num
        doc_segments = blocks_to_segments(blocks, page_num, "seção", tw, mw, mc)
        for seg in doc_segments:
            if not seg["chapter"]:
                seg["chapter"] = f"Seção {doc_num}"
        segments.extend(doc_segments)

    if not segments:
        raise ValueError("Nenhum texto narrável encontrado no intervalo de seções do EPUB.")
    return segments, {"total_units": total, "from": s, "to": e, "unit_label": "seção"}


def _text_md_to_segments(path: Path, ext: str, tw: int, mw: int, mc: int):
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    if ext in (".md", ".markdown"):
        blocks = markdown_to_blocks(text)
    else:
        blocks = []
        for para in re.split(r"\n\s*\n|\n(?=(?:Capítulo|Chapter)\s+\w+)", text):
            p = " ".join(para.split())
            if p:
                blocks.append({"kind": "body", "text": p})
    segments = blocks_to_segments(blocks, 1, "seção", tw, mw, mc)
    return segments, {"total_units": 1, "from": 1, "to": 1, "unit_label": "seção"}


def extract_segments(path: Path, ext: str, start_page: int | None = None, end_page: int | None = None, target_words: int = 80, max_words: int = 105, max_chars: int = 480) -> tuple[list[dict], dict]:
    ext = ext.lower()
    tw, mw, mc = target_words, max_words, max_chars
    if ext == ".pdf":
        segments, meta = _pdf_to_segments(path, start_page, end_page, tw, mw, mc)
    elif ext == ".epub":
        segments, meta = _epub_to_segments(path, tw, mw, mc, start_page, end_page)
    elif ext in SUPPORTED_EXTS:
        segments, meta = _text_md_to_segments(path, ext, tw, mw, mc)
    else:
        raise ValueError(f"Formato não suportado: {ext}. Use PDF, EPUB, MD ou TXT.")
    segments = [s for s in segments if len(s["text"]) >= 2]
    if not segments:
        raise ValueError("Nenhum texto narrável encontrado no documento (PDF escaneado sem OCR?)")
    return segments, meta
