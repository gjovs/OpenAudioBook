import json
import os
import time
from pathlib import Path

import ebooklib.epub as epub
import requests

BASE = os.environ.get("OPENAUDIOBOOK_TEST_URL", "http://127.0.0.1:8000")
ROOT = Path(__file__).resolve().parent.parent
RESULTS = {}


def poll_job(job_id, timeout_s=300):
    t0 = time.time()
    last_stage = None
    while time.time() - t0 < timeout_s:
        r = requests.get(f"{BASE}/api/jobs/{job_id}", timeout=20)
        r.raise_for_status()
        j = r.json()
        if j["stage_label"] != last_stage:
            last_stage = j["stage_label"]
            print(f"  [{int(time.time()-t0):3d}s] {j['progress']['done']}/{j['progress']['total']} | {last_stage}", flush=True)
        if j["status"] not in ("queued", "running"):
            return j, time.time() - t0
        time.sleep(1.5)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout_s}s")


# 0. Static + sample endpoints
assert requests.get(f"{BASE}/").status_code == 200
assert requests.get(f"{BASE}/static/style.css").status_code == 200
assert requests.get(f"{BASE}/static/app.js").status_code == 200
assert requests.get(f"{BASE}/api/sample").status_code == 200
print("Static endpoints OK")

# 1. EPUB ingestion test (real EPUB binary -> segments)
epub_path = Path("data/test_sample.epub")
book = epub.EpubBook()
book.set_identifier("openaudiobook-test-epub")
book.set_title("Test EPUB Narration")
book.set_language("en")
ch1 = epub.EpubHtml(title="Chapter 1", file_name="ch1.xhtml", lang="en")
ch1.content = "<h1>Chapter One: A New Beginning</h1><p>Every great journey begins with a single quiet step into the unknown.</p><p>The morning light danced across the harbor and the birds sang above the waves.</p>"
ch2 = epub.EpubHtml(title="Capitulo 2", file_name="ch2.xhtml", lang="pt")
ch2.content = "<h1>Capítulo Dois: O Retorno</h1><p>Ao anoitecer, os viajantes voltaram para casa com histórias incríveis para contar às crianças.</p>"
book.add_item(ch1)
book.add_item(ch2)
book.toc = (epub.Link("ch1.xhtml", "Chapter 1", "ch1"), epub.Link("ch2.xhtml", "Capitulo 2", "ch2"))
book.add_item(epub.EpubNcx())
book.add_item(epub.EpubNav())
book.spine = ["nav", ch1, ch2]
epub.write_epub(str(epub_path), book)

import sys
sys.path.insert(0, str(ROOT))
from app.documents import extract_segments
from app.language import needs_translation

e_segs, e_meta = extract_segments(epub_path, ".epub")
print(f"EPUB segments ({e_meta}):", [(s["is_heading"], needs_translation(s["text"], "auto")) for s in e_segs])
assert any(s["is_heading"] for s in e_segs), "EPUB chapter heading missing"
pt_body = [s for s in e_segs if "anoitecer" in s["text"]]
assert pt_body and not needs_translation(pt_body[0]["text"], "auto"), "EPUB pt-BR body misdetected"
RESULTS["epub_extraction"] = {"meta": e_meta, "segments": len(e_segs)}

# 2. Full PDF -> Magpie Turbo (auto language: EN pages translated, PT page kept)
pdf_path = ROOT / "samples" / "sample_book_en.pdf"
with open(pdf_path, "rb") as f:
    r = requests.post(
        f"{BASE}/api/jobs",
        files={"file": ("sample_book_en.pdf", f, "application/pdf")},
        data={"engine": "magpie", "voice": "sofia", "lang_mode": "auto"},
        timeout=30,
    )
assert r.status_code == 202, r.text
j1, wall1 = poll_job(r.json()["id"], timeout_s=300)
print("MAGPIE JOB FINAL:", json.dumps({k: j1[k] for k in ("status", "stats")}, ensure_ascii=False), flush=True)
assert j1["status"] == "completed", j1.get("error")
assert all(s["status"] == "done" for s in j1["segments"])
for s in j1["segments"]:
    if s["page"] == 4:
        assert s["needs_translation"] is False, f"PT page translated unexpectedly: {s['orig_text']}"
    else:
        assert s["text_ptbr"], "EN segment not translated"
r_wav = requests.get(BASE + j1["audio_url"], timeout=30)
assert r_wav.status_code == 200 and r_wav.content[:4] == b"RIFF"
(ROOT / "data" / "e2e_magpie_audiobook.wav").write_bytes(r_wav.content)
RESULTS["magpie_pdf_job"] = {"wall_s": round(wall1, 2), "stats": j1["stats"], "segments": len(j1["segments"]), "sample_tr": j1["segments"][1]["text_ptbr"]}

# 3. Subset PDF -> Chatterbox fp16 CUDA Graph (anti-swap flow: server freed, NMT batch CLI, isolated cb worker)
with open(pdf_path, "rb") as f:
    r = requests.post(
        f"{BASE}/api/jobs",
        files={"file": ("sample_book_en.pdf", f, "application/pdf")},
        data={"engine": "chatterbox", "lang_mode": "auto", "precision": "fp16", "start_page": "1", "end_page": "2"},
        timeout=30,
    )
assert r.status_code == 202, r.text
j2, wall2 = poll_job(r.json()["id"], timeout_s=360)
print("CHATTERBOX JOB FINAL:", json.dumps({k: j2[k] for k in ("status", "stats", "error")}, ensure_ascii=False), flush=True)
assert j2["status"] == "completed", j2.get("error")
r_cb_wav = requests.get(BASE + j2["audio_url"], timeout=30)
assert r_cb_wav.status_code == 200 and r_cb_wav.content[:4] == b"RIFF"
RESULTS["chatterbox_pdf_job"] = {
    "wall_s": round(wall2, 2),
    "stats": j2["stats"],
    "segments": [{"t3_tok_s": s["t3_tok_s"], "rtfx": s["rtfx"], "text_ptbr": s["text_ptbr"][:90]} for s in j2["segments"]],
}

time.sleep(3)
sys_out = requests.get(f"{BASE}/api/system", timeout=10).json()
RESULTS["gpu_after_jobs"] = sys_out["gpu"]
RESULTS["magpie_server_after_cb"] = sys_out["magpie_server_ready"]

(ROOT / "data" / "e2e_results.json").write_text(json.dumps(RESULTS, ensure_ascii=False, indent=2), encoding="utf-8")
print("E2E SUMMARY " + json.dumps(RESULTS, ensure_ascii=False, indent=2), flush=True)
