import json
import os
import queue
import subprocess
import threading
import time
import uuid
import wave
from datetime import datetime, timezone
from pathlib import Path

from . import config
from .engines import ACTIVE_CHILD_PROCS, MagpieRuntime, PersistentNmt, _kill_process_tree, kill_all_active_children, merge_wavs, translate_lines_via_cli
from .documents import SUPPORTED_EXTS, extract_segments
from .fluid_runtime import fluid_runtime, resample_wav_file, transcribe_and_trim_reference
from .language import needs_translation
from .mastering import master_waveform, resample_mastered
from .prosody import assemble_between_segments, assemble_phrases, split_into_phrases
from .voice_profiles import get_profile as get_voice_profile

runtime = MagpieRuntime()
nmt_runtime = PersistentNmt()

_jobs: dict[str, dict] = {}
_lock = threading.RLock()
_queue: queue.Queue[str] = queue.Queue()
_worker_thread: threading.Thread | None = None
_active_job_ids: set[str] = set()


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
            "breaths": s.get("breaths", 0),
            "rtfx": s.get("rtfx"),
            "wpm": s.get("wpm"),
        }
        if include_texts:
            item["orig_text"] = s.get("orig_text", "")[:420]
            item["text_ptbr"] = s.get("text_ptbr", "")[:520]
        segs_out.append(item)

    done_count = sum(1 for s in job["segments"] if s["status"] == "done")
    translated_count = sum(1 for s in job["segments"] if (not s.get("needs_translation")) or (s.get("status") != "queued" and bool(s.get("text_ptbr"))))
    total = len(job["segments"])
    total_audio_s = round(sum(s.get("audio_s") or 0.0 for s in job["segments"] if s["status"] == "done"), 2)
    done_segs_live = [s for s in job["segments"] if s["status"] == "done"]
    last_done_seg = done_segs_live[-1] if done_segs_live else None
    live_t3_tok_s = job.get("avg_t3_tok_s")
    if live_t3_tok_s is None and done_segs_live:
        toks_vals = [s["t3_tok_s"] for s in done_segs_live if s.get("t3_tok_s")]
        live_t3_tok_s = round(sum(toks_vals[-3:]) / len(toks_vals[-3:]), 1) if toks_vals else None
    return {
        "id": job["id"],
        "filename": job["filename"],
        "status": job["status"],
        "stage": job.get("stage", ""),
        "stage_label": job.get("stage_label", ""),
        "engine": job["engine"],
        "sample_rate": job.get("sample_rate"),
        "final_sample_rate": job.get("final_sample_rate"),
        "profile_id": job.get("profile_id"),
        "prosody_mode": job.get("prosody_mode"),
        "keep_warm": job.get("keep_warm"),
        "speech_speed": job.get("speech_speed", 1.0),
        "num_steps": job.get("num_steps"),
        "use_sr": job.get("use_sr"),
        "format": job.get("format", "pdf"),
        "profile_name": job.get("profile_name"),
        "ref_transcript_used": job.get("ref_transcript_used", ""),
        "voice": job["voice"],
        "lang_mode": job["lang_mode"],
        "precision": job.get("precision", "fp16"),
        "created_at": job["created_at"],
        "started_ts": job.get("started_ts"),
        "finished_ts": job.get("finished_ts"),
        "started_at": job.get("started_at"),
        "finished_at": job.get("finished_at"),
        "error": job.get("error"),
        "cancel_requested": job.get("cancel_requested", False),
        "pages": job.get("pages"),
        "progress": {
            "done": done_count,
            "translated": translated_count,
            "total": total,
            "pct": round((done_count / total) * 100, 1) if total else 0.0,
            "pct_translated": round((translated_count / total) * 100, 1) if total else 0.0,
        },
        "stats": {
            "total_audio_s": total_audio_s,
            "elapsed_s": round((job.get("finished_ts") or time.time()) - (job.get("started_ts") or job.get("created_ts") or time.time()), 1) if job.get("started_ts") else 0.0,
            "effective_rtfx": round(total_audio_s / job["synth_wall_s"], 2) if job.get("synth_wall_s") and total_audio_s else None,
            "avg_t3_tok_s": live_t3_tok_s,
            "avg_wpm": round(sum(s["wpm"] for s in done_segs_live if s.get("wpm")) / max(1, sum(1 for s in done_segs_live if s.get("wpm"))), 1) if any(s.get("wpm") for s in done_segs_live) else None,
            "translation_s": round(job.get("translation_s", 0.0), 2),
            "sr_s": job.get("sr_s"),
            "sr_applied": job.get("sr_applied"),
            "breaths_added": job.get("breaths_added", 0),
            "load_s": job.get("load_s"),
            "last_rtfx": last_done_seg.get("rtfx") if last_done_seg else None,
        },
        "compress_flac": bool(job.get("compress_flac")),
        "compress_m4a": bool(job.get("compress_m4a")),
        "audio_url": job.get("audio_url") if job["status"] in ("completed", "partial") else None,
        "audio_no_sr_url": (f"/api/jobs/{job['id']}/download?variant=no_sr" if (_job_dir(job["id"]) / "audiobook_no_sr.wav").is_file() else None),
        "downloads": _available_downloads(job),
        "segments": segs_out,
    }


def _available_downloads(job: dict) -> list[dict]:
    jdir = _job_dir(job["id"])
    jid = job["id"]
    sr_flag = bool(job.get("sr_applied") or job.get("use_sr"))
    items = [
        ("master_wav", "WAV master" + (" (com SR)" if sr_flag else ""), ["audiobook.wav"], f"/api/jobs/{jid}/download"),
        ("master_flac", "FLAC lossless" + (" (com SR)" if sr_flag else ""), ["audiobook.flac", "audiobook_sr.flac"], f"/api/jobs/{jid}/download?fmt=flac"),
        ("master_m4a", "M4A compacto" + (" (com SR)" if sr_flag else ""), ["audiobook.m4a", "audiobook_sr.m4a"], f"/api/jobs/{jid}/download?fmt=m4a"),
        ("no_sr_wav", "WAV sem SR", ["audiobook_no_sr.wav"], f"/api/jobs/{jid}/download?variant=no_sr"),
        ("no_sr_flac", "FLAC lossless sem SR", ["audiobook_no_sr.flac", "audiobook_nosr.flac"], f"/api/jobs/{jid}/download?variant=no_sr&fmt=flac"),
        ("no_sr_m4a", "M4A compacto sem SR", ["audiobook_no_sr.m4a", "audiobook_nosr.m4a"], f"/api/jobs/{jid}/download?variant=no_sr&fmt=m4a"),
    ]
    out = []
    for key, label, fnames, url in items:
        p = next((jdir / f for f in fnames if (jdir / f).is_file()), None)
        if p is not None:
            out.append({"key": key, "label": label, "url": url, "size_mb": round(p.stat().st_size / 1e6, 1)})
    return out


def _maybe_compress_outputs(job: dict, jdir: Path) -> None:
    want = []
    if job.get("compress_flac"):
        want.append("flac")
    if job.get("compress_m4a"):
        want.append("m4a")
    if not want:
        return
    from .compression import compress_master_file

    _set_stage(job, "compressing", f"Comprimindo masters para download ({', '.join(f.upper() for f in want)})...")
    _save_manifest(job)
    summary: dict = {"errors": {}}
    targets = [jdir / "audiobook.wav"]
    no_sr_wav = jdir / "audiobook_no_sr.wav"
    if no_sr_wav.is_file() and job.get("sr_applied"):
        targets.append(no_sr_wav)
    for wav_p in targets:
        r = compress_master_file(wav_p, want, m4a_bitrate=str(job.get("compress_bitrate") or "96k"))
        for k, v in (r.get("outputs") or {}).items():
            summary.setdefault(wav_p.stem, {})[k] = v
        summary["errors"].update(r.get("errors") or {})
    job["compression"] = summary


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
    sample_rate: int = 44100,
    num_steps: int = 16,
    use_sr: bool = True,
    instruct: str = "",
    profile_id: str = "sofia_natural",
    prosody_mode: str = "subtle",
    keep_warm: bool = False,
    skip_front_matter: bool = True,
    speech_speed: float = 1.0,
    compress_flac: bool = False,
    compress_m4a: bool = False,
    compress_bitrate: str = "96k",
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

    chunks, doc_meta = extract_segments(source_path, ext, start_page, end_page, skip_front_matter=skip_front_matter)
    fm_skipped = int(doc_meta.get("front_matter_skipped") or 0)
    if fm_skipped:
        print(f"[front-matter] {filename}: {fm_skipped} {doc_meta['unit_label']}(s) inicial(is) puladas — {doc_meta.get('front_matter_reason')} — início em {doc_meta['from']}", flush=True)
    queue_label = "Na fila de processamento"
    if fm_skipped:
        queue_label = f"Na fila · {fm_skipped} {doc_meta['unit_label']}(s) genérica(s) pulada(s) — começando em {doc_meta['unit_label']} {doc_meta['from']}"

    segments = []
    for idx, c in enumerate(chunks):
        nt = needs_translation(c["text"], lang_mode)
        segments.append({
            "index": idx,
            "page": c["page"],
            "unit_label": c.get("unit_label", doc_meta["unit_label"]),
            "chapter": c.get("chapter"),
            "is_heading": c.get("is_heading", False),
            "para_break_before": c.get("para_break_before", True),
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
        "stage_label": queue_label,
        "engine": engine,
        "voice": voice,
        "lang_mode": lang_mode,
        "precision": precision,
        "exaggeration": exaggeration,
        "cfg_weight": cfg_weight,
        "ref_wav": ref_wav,
        "sample_rate": sample_rate,
        "num_steps": num_steps,
        "use_sr": use_sr,
        "instruct": instruct,
        "profile_id": profile_id,
        "prosody_mode": prosody_mode,
        "keep_warm": bool(keep_warm),
        "compress_flac": bool(compress_flac),
        "compress_m4a": bool(compress_m4a),
        "compress_bitrate": compress_bitrate if compress_bitrate in ("48k", "64k", "80k", "96k", "128k") else "96k",
        "speech_speed": round(float(speech_speed), 3),
        "breaths_added": 0,
        "pages": {
            "from": doc_meta["from"],
            "to": doc_meta["to"],
            "total_units": doc_meta["total_units"],
            "unit_label": doc_meta["unit_label"],
            "front_matter_skipped": fm_skipped,
            "front_matter_reason": doc_meta.get("front_matter_reason", ""),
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
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
            else:
                proc.terminate()
        _save_manifest(job)
        return True


def resume_job(job_id: str) -> dict:
    """Requeue an existing job from its manifest checkpoint with the exact same profile/config."""
    with _lock:
        if job_id in _active_job_ids:
            raise ValueError("Este job já está em execução neste servidor.")
        if _active_job_ids:
            raise ValueError("Há outro job sintetizando na GPU agora. Aguarde ou cancele antes de retomar.")
        mp = _manifest_path(job_id)
        if not mp.is_file():
            raise ValueError("Job não encontrado no disco para retomar.")
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        job = dict(manifest)
        jdir = _job_dir(job_id)
        resumed_done = 0
        for seg in job["segments"]:
            idx = seg["index"]
            seg_wav = jdir / "segments" / f"seg_{idx:04d}.wav"
            native_wav = jdir / "native24" / f"seg_{idx:04d}.wav"
            files_ok = seg_wav.is_file() and seg_wav.stat().st_size > 44 and native_wav.is_file() and native_wav.stat().st_size > 44
            if seg.get("status") == "done" and files_ok:
                seg["audio_url"] = f"/api/jobs/{job_id}/segments/{idx}.wav"
                resumed_done += 1
            else:
                if not seg.get("text_ptbr") and not seg.get("needs_translation"):
                    seg["text_ptbr"] = seg["orig_text"]
                seg["status"] = "translated" if seg.get("text_ptbr") else "queued"
        job["cancel_requested"] = False
        job["error"] = None
        job["audio_url"] = None
        job.pop("finished_ts", None)
        job.pop("finished_at", None)
        job["status"] = "queued"
        job["stage"] = "queued"
        job["stage_label"] = f"Retomando do checkpoint ({resumed_done} trechos já prontos preservados · mesmo perfil {job.get('profile_id')})..."
        job["resumed_from_checkpoint"] = True
        _jobs[job_id] = job
        _save_manifest(job)
        _ensure_worker()
        _queue.put(job_id)
        return job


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
                if job and job.get("cancel_requested"):
                    _mark_cancelled(job)
                elif job and job["status"] not in ("cancelled",):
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
        import soundfile as _sf
        from .mastering import limit_peaks
        _y, _sr = _sf.read(str(out_wav), dtype="float32")
        _sf.write(str(out_wav), limit_peaks(master_waveform(_y, _sr), _sr, ceiling=0.89), _sr, subtype="PCM_16")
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
        lines, tr_s = translate_lines_via_cli([s["orig_text"] for s in to_translate], cancel_check=lambda: bool(job.get("cancel_requested")))
        if job.get("cancel_requested") or not lines:
            _mark_cancelled(job)
            return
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


def _synthesize_with_omnivoice(job: dict) -> None:
    import soundfile as sf

    jdir = _job_dir(job["id"])
    target_sr = int(job.get("sample_rate") or 44100)
    prosody_mode = job.get("prosody_mode", "subtle")
    if prosody_mode not in ("off", "subtle", "moderado"):
        prosody_mode = "subtle"
    job["prosody_mode"] = prosody_mode
    steps = int(job.get("num_steps") or 16)
    speech_speed = float(job.get("speech_speed") or 1.0)

    _set_stage(job, "freeing_vram", "Liberando servidor Magpie/NMT para manter a VRAM livre...")
    runtime.stop()
    _set_stage(job, "starting_engine", "Iniciando servidor persistente audio.cpp (lazy load, VRAM liberada em repouso)...")
    fluid_runtime.ensure_running()

    kind = "clone"
    preset_name = None
    ref_wav = None
    ref_text = ""
    instruct = job.get("instruct") or ""

    if job.get("ref_wav") and not job.get("profile_id"):
        _set_stage(job, "transcribing_ref", "Transcrevendo referência com NVIDIA Parakeet ASR...")
        cut_wav, exact_txt = transcribe_and_trim_reference(Path(job["ref_wav"]), jdir / "ref_work")
        ref_wav, ref_text = str(cut_wav), exact_txt
    else:
        profile = get_voice_profile(job.get("profile_id")) or get_voice_profile("sofia_natural")
        kind = profile["kind"]
        job["profile_name"] = profile["name"]
        if kind == "clone":
            ref_wav = profile["ref_wav"]
            ref_text = profile.get("ref_text", "")
            preset_name = profile["id"] if profile.get("builtin") else None
        elif kind == "design":
            instruct = instruct or profile.get("instruct", "")
        # kind == "auto": no reference and no instruct

    job["profile_kind"] = kind
    job["ref_transcript_used"] = ref_text if kind == "clone" else ""
    _save_manifest(job)

    # Warm persistent translation on GPU + warm OmniVoice TTS. Both models are loaded ONCE
    # and pre-warmed before the loop, so no batch ever pays a model reload cost.
    native_dir = jdir / "native24"
    native_dir.mkdir(parents=True, exist_ok=True)
    synth_wall_sum = sum(float(s.get("gen_s") or 0.0) for s in job["segments"] if s.get("status") == "done")
    kind_label = {"clone": "clone BR nativo", "design": "voice design", "auto": "auto voice"}[kind]
    import numpy as np
    import soxr as soxr_local
    from .mastering import limit_peaks

    pending_tr = [s for s in job["segments"] if s.get("needs_translation") and not s.get("text_ptbr")]
    n_segments = len(job["segments"])

    # Phase 1: translate with NMT ALONE on GPU, then fully unload nemo-speech.
    # On checkpoint resume, segments with text_ptbr already saved skip translation entirely.
    if pending_tr:
        _set_stage(job, "starting_engine", "Fase 1/2 · Carregando Riva Translate 4B sozinho na GPU...")
        nmt_runtime.ensure_running()
        _ = nmt_runtime.translate("Hello, how are you?", src="en", dst="pt-BR")
        tr_todo = len(pending_tr)
        tr_done_n = 0
        for idx, seg in enumerate(job["segments"]):
            if job.get("cancel_requested"):
                _mark_cancelled(job)
                return
            if not seg.get("needs_translation") or seg.get("text_ptbr"):
                if not seg.get("text_ptbr"):
                    seg["text_ptbr"] = seg["orig_text"]
                if seg.get("status") != "done":
                    seg["status"] = "translated"
                continue
            seg["status"] = "translating"
            if tr_done_n % 2 == 0 or tr_done_n == tr_todo - 1:
                _set_stage(job, "translating", f"Fase 1/2 · Traduzindo {tr_done_n + 1}/{tr_todo} (Riva 4B sozinho na VRAM, sem TTS disputando)...")
                _save_manifest(job)
            tr_t0 = time.perf_counter()
            seg["text_ptbr"] = nmt_runtime.translate(seg["orig_text"], src="en", dst="pt-BR")
            job["translation_s"] = job.get("translation_s", 0.0) + (time.perf_counter() - tr_t0)
            seg["status"] = "translated"
            tr_done_n += 1
            if tr_done_n % 10 == 0:
                _save_manifest(job)
        for seg in job["segments"]:
            if not seg.get("text_ptbr"):
                seg["text_ptbr"] = seg["orig_text"]
        _save_manifest(job)
        if job.get("cancel_requested"):
            _mark_cancelled(job)
            return

        _set_stage(job, "freeing_vram", "Fase 1/2 concluída · descarregando Riva NMT da GPU para liberar toda a VRAM para a voz...")
        try:
            nmt_runtime.stop()
        except Exception:
            pass
        time.sleep(2.0)
        _save_manifest(job)

    for seg in job["segments"]:
        if not seg.get("text_ptbr"):
            seg["text_ptbr"] = seg["orig_text"]

    # Phase 2: warm TTS alone on the GPU and synthesize with translation already done.
    _set_stage(job, "starting_engine", "Fase 2/2 · Aquecendo motor de voz OmniVoice sozinho na VRAM (aquecimento único por livro)...")
    warm_wav = jdir / "warmup_voice.wav"
    fluid_runtime.synthesize_omnivoice(
        "Olá.", warm_wav,
        kind=kind, preset_name=preset_name if kind == "clone" else None,
        ref_wav=ref_wav, ref_text=ref_text, steps=steps, seed=1,
        instruct=instruct if kind == "design" else None, speed=speech_speed,
    )
    warm_wav.unlink(missing_ok=True)
    _save_manifest(job)

    for idx, seg in enumerate(job["segments"]):
        if job.get("cancel_requested"):
            _mark_cancelled(job)
            return

        native_wav_check = native_dir / f"seg_{seg['index']:04d}.wav"
        seg_wav_check = jdir / "segments" / f"seg_{seg['index']:04d}.wav"
        if seg.get("status") == "done" and native_wav_check.is_file() and seg_wav_check.is_file():
            seg["audio_url"] = f"/api/jobs/{job['id']}/segments/{seg['index']}.wav"
            continue

        if not seg.get("text_ptbr"):
            seg["text_ptbr"] = seg["orig_text"]
        seg["status"] = "synthesizing"
        _set_stage(job, "synthesizing", f"Fase 2/2 · Sintetizando {idx + 1}/{n_segments} · {kind_label} ({steps} passos · NMT fora da VRAM)...")
        _save_manifest(job)

        text = seg["text_ptbr"]
        native_wav = native_dir / f"seg_{seg['index']:04d}.wav"
        native_sr = 24000
        seg_breaths = 0

        phrases = [] if kind != "clone" or seg.get("is_heading") else split_into_phrases(text, max_words=32)
        seg_seed = 42 + seg["index"] if kind == "clone" else 7
        spoken_s = 0.0
        if len(phrases) <= 1:
            gen_s, _dur_tts, native_sr = fluid_runtime.synthesize_omnivoice(
                text, native_wav,
                kind=kind, preset_name=preset_name if kind == "clone" else None,
                ref_wav=ref_wav, ref_text=ref_text, steps=steps,
                seed=seg_seed, instruct=instruct if kind == "design" else None,
                speed=speech_speed,
            )
            spoken_s = float(_dur_tts or 0.0)
            arr, _ = sf.read(str(native_wav), dtype="float32")
        else:
            ph_wavs = []
            gen_s = 0.0
            for p_idx, ph_text in enumerate(phrases):
                if job.get("cancel_requested"):
                    _mark_cancelled(job)
                    return
                ph_path = native_dir / f"seg_{seg['index']:04d}_ph{p_idx:02d}.wav"
                w_s, ph_dur, ph_sr = fluid_runtime.synthesize_omnivoice(
                    ph_text, ph_path,
                    kind=kind, preset_name=preset_name if kind == "clone" else None,
                    ref_wav=ref_wav, ref_text=ref_text, steps=steps,
                    seed=100 + seg["index"] * 31 + p_idx,
                    instruct=instruct if kind == "design" else None,
                    speed=speech_speed,
                )
                spoken_s += float(ph_dur or 0.0)
                native_sr = ph_sr
                gen_s += w_s
                arr_p, _ = sf.read(str(ph_path), dtype="float32")
                ph_wavs.append(arr_p)
            arr, seg_breaths = assemble_phrases(ph_wavs, phrases, native_sr, prosody_mode, seed=500 + seg["index"])

        mastered = master_waveform(arr, native_sr)
        audio_s = len(mastered) / float(native_sr)
        sf.write(str(native_wav), mastered, native_sr, subtype="PCM_16")

        prev_arr = soxr_local.resample(mastered, native_sr, target_sr, quality="VHQ") if native_sr != target_sr else mastered
        prev_arr = limit_peaks(prev_arr.astype(np.float32), target_sr, ceiling=0.89)
        seg_wav = jdir / "segments" / f"seg_{seg['index']:04d}.wav"
        sf.write(str(seg_wav), prev_arr, target_sr, subtype="PCM_16")

        synth_wall_sum += gen_s
        job["breaths_added"] = job.get("breaths_added", 0) + seg_breaths
        seg["status"] = "done"
        done_now = sum(1 for x in job["segments"] if x["status"] == "done")
        seg["gen_s"] = round(gen_s, 3)
        seg["audio_s"] = round(audio_s, 3)
        seg["rtfx"] = round(audio_s / max(gen_s, 1e-6), 2)
        seg["wpm"] = round(len(seg["text_ptbr"].split()) / max(spoken_s, 0.1) * 60, 1) if spoken_s > 0 else None
        seg["breaths"] = seg_breaths
        seg["native_sr"] = native_sr
        seg["sample_rate"] = target_sr
        seg["audio_url"] = f"/api/jobs/{job['id']}/segments/{seg['index']}.wav"
        job["synth_wall_s"] = round(synth_wall_sum, 3)
        job["stage_label"] = f"Síntese ({done_now}/{n_segments} trechos com áudio · {seg['rtfx']:.2f}x RT)"
        _save_manifest(job)

    done_segs = [s for s in job["segments"] if s["status"] == "done"]
    native_wavs = [native_dir / f"seg_{s['index']:04d}.wav" for s in done_segs]
    master_native = jdir / "master_native24.wav"

    if done_segs:
        arrs = [sf.read(str(p), dtype="float32")[0] for p in native_wavs]
        b_kinds = []
        for i in range(len(done_segs) - 1):
            if done_segs[i].get("is_heading"):
                b_kinds.append("heading")
            elif done_segs[i + 1].get("para_break_before", True):
                b_kinds.append("paragraph")
            else:
                b_kinds.append("sentence")
        master_arr, master_breaths = assemble_between_segments(arrs, b_kinds, int(done_segs[0].get("native_sr") or 24000), prosody_mode, seed=77)
        sf.write(str(master_native), master_arr, int(done_segs[0].get("native_sr") or 24000), subtype="PCM_16")
        job["breaths_added"] = job.get("breaths_added", 0) + master_breaths
    _save_manifest(job)

    from .mastering import resample_wav_file as resample_wav_stream, stitch_sr_wav_file

    # Always produce the non-SR master (48 kHz) via streaming (constant RAM even for 20h books)
    _set_stage(job, "mastering_audio", "Gerando audiobook master sem SR (resample soxr VHQ em streaming)...")
    _save_manifest(job)
    no_sr_path = jdir / "audiobook_no_sr.wav"
    resample_wav_stream(master_native, no_sr_path, target_sr=target_sr)

    if job.get("use_sr", True) and len(done_segs) > 0:
        _set_stage(job, "super_resolving", "Super-resolução neural MossFormer2 SR em blocos de 2 min (com checkpoint em disco)...")
        _save_manifest(job)
        fluid_runtime.unload_models(["omnivoice"])
        sr_out_path = jdir / "audiobook_sr_tmp.wav"

        def _sr_fn(in_p, out_p):
            w_s = fluid_runtime.super_resolve_48k(in_p, out_p)
            arr, sr_real = sf.read(str(out_p), dtype="float32")
            return arr, sr_real

        t_sr0 = time.perf_counter()

        def _sr_prog(done_c, total_c):
            if done_c % 2 == 0 or done_c == total_c:
                _set_stage(job, "super_resolving", f"Super-resolução neural MossFormer2 SR · bloco {done_c}/{total_c} ({round(done_c/total_c*100)}%)...")
                job["stats"] = {**job.get("stats", {}), "sr_done_chunks": done_c, "sr_total_chunks": total_c}
                _save_manifest(job)

        failed_chunks = 0
        total_chunks = 0
        try:
            failed_chunks, total_chunks = stitch_sr_wav_file(
                master_native, sr_out_path, 48000, _sr_fn,
                chunk_sec=120.0, overlap_sec=1.0, on_progress=_sr_prog,
                work_dir=jdir / "sr_stream_work",
            )
            job["sr_s"] = round(time.perf_counter() - t_sr0, 2)
            job["sr_failed_chunks"] = failed_chunks
            job["sr_applied"] = failed_chunks == 0
            if sr_out_path.is_file():
                os.replace(str(sr_out_path), str(jdir / "audiobook.wav"))
            else:
                import shutil
                shutil.copyfile(str(no_sr_path), str(jdir / "audiobook.wav"))
                job["sr_applied"] = False
        except Exception as sr_err:
            job["sr_applied"] = False
            job["sr_fallback_reason"] = f"SR abortado ({str(sr_err)[:120]}); entregue master sem SR"
            import shutil
            shutil.copyfile(str(no_sr_path), str(jdir / "audiobook.wav"))
    else:
        import shutil
        shutil.copyfile(str(no_sr_path), str(jdir / "audiobook.wav"))
    job["final_sample_rate"] = target_sr
    job["audio_url"] = f"/api/jobs/{job['id']}/download"
    try:
        _maybe_compress_outputs(job, jdir)
    except Exception as cmp_err:
        job["compression_error"] = str(cmp_err)[:200]
    job["status"] = "partial" if job.get("cancel_requested") else "completed"
    job["stage"] = "done"
    extra = f" · {job['breaths_added']} respiros sutis" if job["prosody_mode"] != "off" else ""
    comp_note = " · FLAC/M4A disponíveis" if job.get("compression") else ""
    job["stage_label"] = f"Audiobook concluído em {job['final_sample_rate']} Hz ({'SR neural' if job.get('sr_applied') else 'resample sinc'}){extra}{comp_note}"
    job["finished_at"] = _now()
    job["finished_ts"] = time.time()
    _save_manifest(job)


def _finalize_job(job: dict, jdir: Path, partial: bool = False) -> None:
    done_segs = [s for s in job["segments"] if s["status"] == "done"]
    done_wavs = [jdir / "segments" / f"seg_{s['index']:04d}.wav" for s in done_segs]
    if done_wavs:
        pauses = [0.65 if s.get("is_heading") else 0.18 for s in done_segs[:-1]]
        merged = jdir / "audiobook_raw_sr.wav"
        merge_wavs(done_wavs, merged, pauses_s=pauses)
        target_sr = int(job.get("sample_rate") or 44100)
        with wave.open(str(merged), "rb") as w:
            native_sr = w.getframerate()
        import soundfile as _sf
        _arr, _ = _sf.read(str(merged), dtype="float32")
        _final_arr = resample_mastered(_arr, native_sr, target_sr)
        _sf.write(str(jdir / "audiobook.wav"), _final_arr, target_sr, subtype="PCM_16")
        merged.unlink(missing_ok=True)
        job["final_sample_rate"] = target_sr
        job["audio_url"] = f"/api/jobs/{job['id']}/download"
        try:
            _maybe_compress_outputs(job, jdir)
        except Exception as cmp_err:
            job["compression_error"] = str(cmp_err)[:200]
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
        _active_job_ids.add(job_id)
    try:
        if job.get("cancel_requested"):
            _mark_cancelled(job)
            return
        job["started_ts"] = time.time()
        job["started_at"] = _now()
        job["status"] = "running"
        _save_manifest(job)
        if job["engine"] == "chatterbox":
            _synthesize_with_chatterbox(job)
        elif job["engine"] == "omnivoice":
            _synthesize_with_omnivoice(job)
        else:
            _synthesize_with_magpie(job)
    finally:
        with _lock:
            _active_job_ids.discard(job_id)
        # By default never leave models hogging VRAM after a job finishes.
        if os.environ.get("OPENAUDIOBOOK_KEEP_WARM") != "1" and not job.get("keep_warm"):
            try:
                if job["engine"] == "magpie":
                    runtime.stop()
                    nmt_runtime.stop()
                else:
                    fluid_runtime.unload_models(None)
                    nmt_runtime.stop()
            except Exception:
                pass


def os_python() -> str:
    import sys
    return sys.executable


IDLE_UNLOAD_S = int(os.environ.get("OPENAUDIOBOOK_IDLE_UNLOAD_S", "120"))


def is_magpie_busy() -> bool:
    with _lock:
        return any(
            j.get("status") == "running" and j.get("engine") == "magpie"
            for j in _jobs.values()
        )


def is_any_job_running() -> bool:
    with _lock:
        return any(j.get("status") == "running" for j in _jobs.values())


def free_vram_now() -> None:
    if is_any_job_running():
        raise RuntimeError("Existe um job em execução agora. Cancele-o ou use 'Parar tudo e liberar GPU' para forçar.")
    nmt_runtime.stop()
    runtime.stop()
    fluid_runtime.stop()


def cancel_all_jobs() -> int:
    count = 0
    with _lock:
        ids = [jid for jid, j in _jobs.items() if j.get("status") in ("running", "queued")]
    for jid in ids:
        if request_cancel(jid):
            count += 1
    return count


def stop_all_and_free() -> dict:
    t_start = time.perf_counter()
    cancelled = cancel_all_jobs()
    # Immediate process-tree termination (never waits on model locks or HTTP timeouts)
    kill_all_active_children()
    try:
        fluid_runtime.stop(force=True)
    except Exception:
        pass
    try:
        nmt_runtime.stop()
    except Exception:
        pass
    try:
        runtime.stop()
    except Exception:
        pass
    with _lock:
        for j in _jobs.values():
            if j.get("status") == "running" and j.get("cancel_requested"):
                _mark_cancelled(j)
    return {"ok": True, "cancelled_jobs": cancelled, "elapsed_s": round(time.perf_counter() - t_start, 2)}


def start_idle_watchdog() -> None:
    import threading as _t

    def _loop():
        while True:
            time.sleep(15)
            try:
                if IDLE_UNLOAD_S <= 0:
                    continue
                proc = runtime.proc
                server_alive = (proc is not None and proc.poll() is None) or runtime._server_port_alive()
                if not server_alive or is_magpie_busy():
                    continue
                idle_for = time.time() - runtime.last_activity
                if idle_for >= IDLE_UNLOAD_S:
                    runtime.stop()
                    msg = f"[OpenAudioBook] Magpie/NMT descarregado apos {int(idle_for)}s ocioso (VRAM liberada)."
                    print(msg, flush=True)
                    with open(config.DATA_DIR / "idle_unload.log", "a", encoding="utf-8") as f:
                        f.write(f"{_now()} {msg}\n")
            except Exception:
                pass

    t = _t.Thread(target=_loop, name="idle-vram-watchdog", daemon=True)
    t.start()


def warm_magpie_in_background() -> None:
    def _warm():
        try:
            runtime.ensure_running()
        except Exception as e:
            runtime.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(config.DATA_DIR / "warm_error.log", "a", encoding="utf-8") as f:
                f.write(str(e) + "\n")

    threading.Thread(target=_warm, name="magpie-warmup", daemon=True).start()
