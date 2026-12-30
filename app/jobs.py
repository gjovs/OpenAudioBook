import json
import queue
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import config
from .engines import MagpieRuntime, merge_wavs, translate_lines_via_cli
from .documents import SUPPORTED_EXTS, extract_segments
from .language import needs_translation

runtime = MagpieRuntime()

_jobs: dict[str, dict] = {}
_lock = threading.RLock()
_queue: queue.Queue[str] = queue.Queue()
_worker_thread: threading.Thread | None = None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _job_dir(job_id: str) -> Path:
    return config.JOBS_DIR / job_id


def _manifest_path(job_id: str) -> Path:
    return _job_dir(job_id) / "manifest.json"


def _save_manifest(job: dict) -> None:
    path = _manifest_path(job["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    serializable = {k: v for k, v in job.items() if not k.startswith("_")}
    tmp.write_text(json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def public_job(job: dict, include_texts: bool = True) -> dict:
    segs_out = []
    for s in job["segments"]:
        item = {
            "index": s["index"],
            "page": s["page"],
            "unit_label": s.get("unit_label", "página"),
            "chapter": s.get("chapter"),
            "is_heading": s.get("is_heading", False),
            "status": s["status"],
            "needs_translation": s.get("needs_translation"),
            "audio_url": s.get("audio_url"),
            "audio_s": s.get("audio_s"),
            "gen_s": s.get("gen_s"),
            "t3_tok_s": s.get("t3_tok_s"),
            "rtfx": s.get("rtfx"),
        }
        if include_texts:
            item["orig_text"] = s.get("orig_text", "")[:420]
            item["text_ptbr"] = s.get("text_ptbr", "")[:520]
        segs_out.append(item)

    done_count = sum(1 for s in job["segments"] if s["status"] == "done")
    total = len(job["segments"])
    total_audio_s = round(sum(s.get("audio_s") or 0.0 for s in job["segments"] if s["status"] == "done"), 2)
    return {
        "id": job["id"],
        "filename": job["filename"],
        "status": job["status"],
        "stage": job.get("stage", ""),
        "stage_label": job.get("stage_label", ""),
        "engine": job["engine"],
        "format": job.get("format", "pdf"),
        "voice": job["voice"],
        "lang_mode": job["lang_mode"],
        "precision": job.get("precision", "fp16"),
        "created_at": job["created_at"],
        "started_at": job.get("started_at"),
        "finished_at": job.get("finished_at"),
        "error": job.get("error"),
        "cancel_requested": job.get("cancel_requested", False),
        "pages": job.get("pages"),
        "progress": {
            "done": done_count,
            "total": total,
            "pct": round((done_count / total) * 100, 1) if total else 0.0,
        },
        "stats": {
            "total_audio_s": total_audio_s,
            "elapsed_s": round((job.get("finished_ts") or time.time()) - (job.get("started_ts") or job.get("created_ts") or time.time()), 1) if job.get("started_ts") else 0.0,
            "effective_rtfx": round(total_audio_s / job["synth_wall_s"], 2) if job.get("synth_wall_s") and total_audio_s else None,
            "avg_t3_tok_s": job.get("avg_t3_tok_s"),
            "translation_s": round(job.get("translation_s", 0.0), 2),
            "load_s": job.get("load_s"),
        },
        "audio_url": job.get("audio_url") if job["status"] in ("completed", "partial") else None,
        "segments": segs_out,
    }


def get_job(job_id: str) -> dict | None:
    with _lock:
        job = _jobs.get(job_id)
    if job:
        return job
    mpath = _manifest_path(job_id)
    if mpath.is_file():
        try:
            return json.loads(mpath.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def list_jobs() -> list[dict]:
    with _lock:
        live = {jid: j for jid, j in _jobs.items()}
    if config.JOBS_DIR.is_dir():
        for d in sorted(config.JOBS_DIR.iterdir(), key=lambda p: p.name, reverse=True):
            if d.name not in live and (d / "manifest.json").is_file():
                try:
                    live[d.name] = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
                except Exception:
                    pass
    items = sorted(live.values(), key=lambda j: j.get("created_at", ""), reverse=True)
    return [public_job(j, include_texts=False) for j in items[:30]]


def create_job(
    filename: str,
    file_bytes: bytes,
    *,
    engine: str,
    voice: str,
    lang_mode: str,
    start_page: int | None,
    end_page: int | None,
    exaggeration: float,
    cfg_weight: float,
    precision: str,
    ref_audio_bytes: bytes | None = None,
    ref_audio_ext: str = ".wav",
) -> dict:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTS:
        raise ValueError(f"Extensão {ext} não suportada. Use PDF, EPUB, MD ou TXT.")
    job_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    jdir = _job_dir(job_id)
    (jdir / "segments").mkdir(parents=True, exist_ok=True)
    source_path = jdir / f"source{ext}"
    source_path.write_bytes(file_bytes)

    ref_wav = None
    if ref_audio_bytes:
        clean_ext = ref_audio_ext if ref_audio_ext.startswith(".") else "." + ref_audio_ext
        ref_path = jdir / f"reference{clean_ext}"
        ref_path.write_bytes(ref_audio_bytes)
        ref_wav = str(ref_path)

    chunks, doc_meta = extract_segments(source_path, ext, start_page, end_page)

    segments = []
    for idx, c in enumerate(chunks):
        nt = needs_translation(c["text"], lang_mode)
        segments.append({
            "index": idx,
            "page": c["page"],
            "unit_label": c.get("unit_label", doc_meta["unit_label"]),
            "chapter": c.get("chapter"),
            "is_heading": c.get("is_heading", False),
            "orig_text": c["text"],
            "text_ptbr": "" if nt else c["text"],
            "needs_translation": nt,
            "status": "queued",
            "audio_url": None,
            "audio_s": None,
            "gen_s": None,
        })

    job = {
        "id": job_id,
        "filename": filename,
        "format": ext.lstrip("."),
        "status": "queued",
        "stage": "queued",
        "stage_label": "Na fila de processamento",
        "engine": engine,
        "voice": voice,
        "lang_mode": lang_mode,
        "precision": precision,
        "exaggeration": exaggeration,
        "cfg_weight": cfg_weight,
        "ref_wav": ref_wav,
        "pages": {
            "from": doc_meta["from"],
            "to": doc_meta["to"],
            "total_units": doc_meta["total_units"],
            "unit_label": doc_meta["unit_label"],
        },
        "created_at": _now(),
        "created_ts": time.time(),
        "segments": segments,
        "translation_s": 0.0,
        "synth_wall_s": 0.0,
        "cancel_requested": False,
        "error": None,
        "audio_url": None,
    }
    with _lock:
        _jobs[job_id] = job
    _save_manifest(job)
    _ensure_worker()
    _queue.put(job_id)
    return job


def request_cancel(job_id: str) -> bool:
    with _lock:
        job = _jobs.get(job_id)
        if not job or job["status"] not in ("queued", "running"):
            return False
        job["cancel_requested"] = True
        job["stage_label"] = "Cancelamento solicitado..."
        proc = job.get("_cb_proc")
        if proc is not None and proc.poll() is None:
            proc.terminate()
        _save_manifest(job)
        return True


def _ensure_worker() -> None:
    global _worker_thread
    if _worker_thread is None or not _worker_thread.is_alive():
        _worker_thread = threading.Thread(target=_worker_loop, name="audiobook-worker", daemon=True)
        _worker_thread.start()


def _worker_loop() -> None:
    while True:
        job_id = _queue.get()
        try:
            _run_job(job_id)
        except Exception as e:
            with _lock:
                job = _jobs.get(job_id)
                if job and job["status"] not in ("cancelled",):
                    job["status"] = "failed"
                    job["error"] = str(e)
                    job["stage_label"] = "Falha no processamento"
                    job["finished_at"] = _now()
                    job["finished_ts"] = time.time()
                    _save_manifest(job)
        finally:
            _queue.task_done()


def _set_stage(job: dict, stage: str, label: str) -> None:
    job["stage"] = stage
    job["stage_label"] = label
    _save_manifest(job)


def _synthesize_with_magpie(job: dict) -> None:
    jdir = _job_dir(job["id"])
    _set_stage(job, "loading_engine", "Aquecendo servidor CUDA (Magpie + Riva Translate)...")
    t0 = time.perf_counter()
    runtime.ensure_running()
    job["load_s"] = round(time.perf_counter() - t0, 2)
    job["synth_wall_s"] = 0.0

    for seg in job["segments"]:
        if job.get("cancel_requested"):
            _mark_cancelled(job)
            return
        job["status"] = "running"
        seg["status"] = "synthesizing"

        if seg["needs_translation"]:
            _set_stage(job, "translating", f"Traduzindo trecho {seg['index'] + 1} EN -> pt-BR (Riva 4B)...")
            t_tr = time.perf_counter()
            seg["text_ptbr"] = runtime.translate(seg["orig_text"])
            job["translation_s"] += time.perf_counter() - t_tr
        else:
            seg["text_ptbr"] = seg["orig_text"]
            _set_stage(job, "synthesizing", f"Sintetizando trecho {seg['index'] + 1} em voz feminina ({job['voice']})...")

        _save_manifest(job)
        out_wav = jdir / "segments" / f"seg_{seg['index']:04d}.wav"
        synth_s, audio_s = runtime.synthesize_magpie(seg["text_ptbr"], out_wav, voice=job["voice"])
        job["synth_wall_s"] += synth_s
        seg["gen_s"] = round(synth_s, 3)
        seg["audio_s"] = round(audio_s, 3)
        seg["rtfx"] = round(audio_s / max(synth_s, 1e-6), 2)
        seg["status"] = "done"
        seg["audio_url"] = f"/api/jobs/{job['id']}/segments/{seg['index']}.wav"
        _save_manifest(job)

    _finalize_job(job, jdir, partial=False)


def _synthesize_with_chatterbox(job: dict) -> None:
    jdir = _job_dir(job["id"])
    # Anti-swap rule: never run Chatterbox while NMT+Magpie server holds VRAM.
    _set_stage(job, "freeing_vram", "Liberando VRAM do servidor Magpie/NMT antes de carregar Chatterbox...")
    runtime.stop()

    to_translate = [s for s in job["segments"] if s["needs_translation"]]
    for s in job["segments"]:
        if not s["needs_translation"]:
            s["text_ptbr"] = s["orig_text"]
            s["status"] = "translated"

    if to_translate:
        _set_stage(job, "translating", f"Traduzindo {len(to_translate)} trecho(s) em lote (NMT libera VRAM ao terminar)...")
        lines, tr_s = translate_lines_via_cli([s["orig_text"] for s in to_translate])
        job["translation_s"] = tr_s
        for s, txt in zip(to_translate, lines):
            s["text_ptbr"] = txt
            s["status"] = "translated"
        _save_manifest(job)

    for s in job["segments"]:
        s["status"] = "queued_synth"
    _save_manifest(job)

    payload = {
        "precision": job.get("precision", "fp16"),
        "ref_wav": job.get("ref_wav") or str(config.DEFAULT_REF_WAV),
        "exaggeration": job.get("exaggeration", 0.5),
        "cfg_weight": job.get("cfg_weight", 0.5),
        "temperature": 0.8,
        "segments": [{"index": s["index"], "text_ptbr": s["text_ptbr"], "seed": 42} for s in job["segments"]],
    }
    (jdir / "cb_payload.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    _set_stage(job, "synthesizing", f"Sintetizando com Chatterbox pt-BR (CUDA Graph, {job.get('precision', 'fp16')})...")
    t_load0 = time.perf_counter()
    cmd = [os_python(), "-m", "app.cb_worker", "--job-dir", str(jdir)]
    proc = subprocess.Popen(
        cmd,
        cwd=str(config.PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    job["_cb_proc"] = proc
    by_index = {s["index"]: s for s in job["segments"]}
    done_msg = None
    synth_wall_sum = 0.0
    non_json_tail = []
    worker_log_path = jdir / "cb_worker.log"

    with open(worker_log_path, "w", encoding="utf-8") as wlog:
        for raw_line in proc.stdout:
            wlog.write(raw_line)
            wlog.flush()
            line = raw_line.strip()
            if not line.startswith("{"):
                if line:
                    non_json_tail.append(line)
                    non_json_tail[:] = non_json_tail[-12:]
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                non_json_tail.append(line)
                non_json_tail[:] = non_json_tail[-12:]
                continue
            mtype = msg.get("type")
            if mtype == "ready":
                job["load_s"] = msg.get("load_s")
                job["t3_precision"] = msg.get("t3_target_dtype")
                _save_manifest(job)
            elif mtype == "segment_done":
                seg = by_index.get(int(msg["index"]))
                if seg:
                    seg["status"] = "done"
                    seg["gen_s"] = msg.get("gen_s")
                    seg["audio_s"] = msg.get("audio_s")
                    seg["rtfx"] = msg.get("rtfx")
                    seg["t3_tok_s"] = msg.get("t3_tok_s")
                    seg["audio_url"] = f"/api/jobs/{job['id']}/segments/{seg['index']}.wav"
                    synth_wall_sum += msg.get("gen_s", 0.0)
                    job["synth_wall_s"] = round(synth_wall_sum, 3)
                    job["stage_label"] = f"Sintetizando (T3 ~{msg.get('t3_tok_s', 0):.0f} tok/s, {msg.get('rtfx', 0):.2f}x RT)"
                    _save_manifest(job)
            elif mtype == "done":
                done_msg = msg

    rc = proc.wait()
    job["_cb_proc"] = None
    if job.get("cancel_requested"):
        _mark_cancelled(job)
        return
    if rc != 0 and not done_msg:
        job["status"] = "failed"
        tail_msg = " | ".join(non_json_tail[-4:])[:500]
        job["error"] = f"Worker Chatterbox encerrou com código {rc}. {tail_msg} (log completo em cb_worker.log)"
        job["finished_at"] = _now()
        job["finished_ts"] = time.time()
        _save_manifest(job)
        return
    if done_msg:
        job["avg_t3_tok_s"] = done_msg.get("avg_t3_tok_s")
        job["synth_wall_s"] = done_msg.get("total_wall_s", job.get("synth_wall_s", 0))
    _finalize_job(job, jdir, partial=any(s["status"] != "done" for s in job["segments"]))


def _finalize_job(job: dict, jdir: Path, partial: bool = False) -> None:
    done_segs = [s for s in job["segments"] if s["status"] == "done"]
    done_wavs = [jdir / "segments" / f"seg_{s['index']:04d}.wav" for s in done_segs]
    if done_wavs:
        pauses = [0.65 if s.get("is_heading") else 0.18 for s in done_segs[:-1]]
        merge_wavs(done_wavs, jdir / "audiobook.wav", pauses_s=pauses)
        job["audio_url"] = f"/api/jobs/{job['id']}/download"
    job["status"] = "partial" if (partial or job.get("cancel_requested")) else "completed"
    job["stage"] = "done"
    job["stage_label"] = "Audiobook concluído" if job["status"] == "completed" else "Processamento parcial"
    job["finished_at"] = _now()
    job["finished_ts"] = time.time()
    _save_manifest(job)


def _mark_cancelled(job: dict) -> None:
    for s in job["segments"]:
        if s["status"] != "done":
            s["status"] = "cancelled"
    job["status"] = "cancelled"
    job["stage"] = "cancelled"
    job["stage_label"] = "Cancelado pelo usuário"
    job["finished_at"] = _now()
    job["finished_ts"] = time.time()
    _save_manifest(job)


def _run_job(job_id: str) -> None:
    with _lock:
        job = _jobs.get(job_id)
    if not job:
        return
    if job.get("cancel_requested"):
        _mark_cancelled(job)
        return
    job["started_ts"] = time.time()
    job["started_at"] = _now()
    job["status"] = "running"
    _save_manifest(job)
    if job["engine"] == "chatterbox":
        _synthesize_with_chatterbox(job)
    else:
        _synthesize_with_magpie(job)


def os_python() -> str:
    import sys
    return sys.executable


def warm_magpie_in_background() -> None:
    def _warm():
        try:
            runtime.ensure_running()
        except Exception as e:
            runtime.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(config.DATA_DIR / "warm_error.log", "a", encoding="utf-8") as f:
                f.write(str(e) + "\n")

    threading.Thread(target=_warm, name="magpie-warmup", daemon=True).start()
