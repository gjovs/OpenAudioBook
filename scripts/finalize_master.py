"""Finalize a synthesized job's full audiobook (with and without neural SR) from disk.

Uses streaming window-by-window processing with constant RAM and per-block SR
checkpoints on disk, so long books (many hours) never OOM and can be resumed.

Usage:
    python scripts/finalize_master.py --job-id <JOB_ID> [--no-sr-only]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import config  # noqa: E402
from app.fluid_runtime import fluid_runtime  # noqa: E402
from app.mastering import resample_wav_file, stitch_sr_wav_file  # noqa: E402


def _now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--no-sr-only", action="store_true")
    ap.add_argument("--compress-flac", action="store_true", help="Export FLAC lossless masters too")
    ap.add_argument("--compress-m4a", action="store_true", help="Export AAC M4A masters too")
    ap.add_argument("--compress-bitrate", default="96k")
    args = ap.parse_args()

    jdir = config.JOBS_DIR / args.job_id
    manifest_path = jdir / "manifest.json"
    master_native = jdir / "master_native24.wav"
    if not master_native.is_file():
        raise FileNotFoundError(f"master_native24.wav ausente em {master_native}")

    def load_m() -> dict:
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    def save_m(m: dict) -> None:
        tmp = manifest_path.with_suffix(".json.tmp_finalize")
        tmp.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(str(tmp), str(manifest_path))

    target_sr = int(load_m().get("sample_rate") or 48000)
    no_sr_path = jdir / "audiobook_no_sr.wav"

    if not no_sr_path.is_file():
        t0 = time.perf_counter()
        print(f"[finalize] Gerando master sem SR ({target_sr} Hz) em streaming...", flush=True)

        def _p_rs(done: int, total: int) -> None:
            if done % 10 == 0 or done == total:
                m = load_m()
                m["stage_label"] = f"Gerando master sem SR · bloco {done}/{total}"
                save_m(m)

        m0 = load_m()
        m0["status"] = "running"
        m0["stage"] = "mastering_audio"
        m0["error"] = None
        m0["stage_label"] = "Gerando audiobook master sem SR (streaming)..."
        save_m(m0)
        resample_wav_file(master_native, no_sr_path, target_sr=target_sr, on_progress=_p_rs)
        print(f"[finalize] Sem SR pronto em {time.perf_counter() - t0:.1f}s: {no_sr_path}", flush=True)

    info_ns = sf.info(str(no_sr_path))
    print(f"[finalize] Sem SR info: {info_ns.duration/3600:.2f}h, {info_ns.samplerate} Hz", flush=True)

    m = load_m()
    m["audio_url"] = f"/api/jobs/{args.job_id}/download?variant=no_sr"
    m["final_sample_rate"] = target_sr

    if args.no_sr_only or not m.get("use_sr", True):
        m["status"] = "completed"
        m["stage"] = "done"
        m["sr_applied"] = False
        m["finished_ts"] = time.time()
        m["finished_at"] = _now()
        m["stage_label"] = f"Audiobook concluído sem SR em {target_sr} Hz"
        save_m(m)
        return 0

    m["status"] = "running"
    m["stage"] = "super_resolving"
    m["error"] = None
    m["stage_label"] = "Super-resolução neural MossFormer2 SR · preparando..."
    save_m(m)

    fluid_runtime.unload_models(["omnivoice"])

    def _sr_fn(in_p: Path, out_p: Path):
        w_s = fluid_runtime.super_resolve_48k(in_p, out_p)
        arr, sr_real = sf.read(str(out_p), dtype="float32")
        _last_wall[0] = w_s
        return arr, sr_real

    _last_wall = [0.0]
    sr_out = jdir / "audiobook_sr_stream.wav"
    t_sr0 = time.perf_counter()

    def run_pass(pass_label: str) -> tuple[int, int]:
        state = {"t": 0.0, "n": 0, "sum_audio": 0.0}

        def _prog(done: int, total: int) -> None:
            now = time.perf_counter()
            elapsed = now - t_sr0
            eta_s = (elapsed / max(1, done)) * (total - done) if done > 0 else 0.0
            eta_min = int(eta_s // 60)
            eta_sec = int(eta_s % 60)
            mm = load_m()
            mm["stage"] = "super_resolving"
            mm["status"] = "running"
            mm["stage_label"] = (
                f"SR neural · bloco {done}/{total} ({round(done/total*100)}%) · "
                f"ETA ~{eta_min}min {eta_sec:02d}s"
            )
            mm["sr_s"] = round(elapsed, 1)
            mm["stats"] = {**mm.get("stats", {}), "sr_applied": None, "sr_s": round(elapsed, 1)}
            save_m(mm)
            if done % 5 == 0 or done == total:
                print(f"[finalize] {pass_label} bloco {done}/{total} · decorrido {elapsed/60:.1f}min · ETA ~{eta_min}m{eta_sec:02d}s", flush=True)

        return stitch_sr_wav_file(
            master_native, sr_out, 48000, _sr_fn,
            chunk_sec=120.0, overlap_sec=1.0,
            on_progress=_prog, work_dir=jdir / "sr_stream_work",
            max_retries=2,
        )

    failed, total_w = run_pass("SR")
    if failed > 0:
        print(f"[finalize] {failed}/{total_w} blocos falharam na 1a passada; tentando recompletar apenas os faltantes...", flush=True)
        failed, total_w = run_pass("SR retry")

    if sr_out.is_file():
        os.replace(str(sr_out), str(jdir / "audiobook.wav"))
        sr_applied = failed == 0
    else:
        import shutil
        shutil.copyfile(str(no_sr_path), str(jdir / "audiobook.wav"))
        sr_applied = False

    sr_wall = round(time.perf_counter() - t_sr0, 2)
    m = load_m()
    m["status"] = "completed"
    m["stage"] = "done"
    m["error"] = None
    m["sr_applied"] = sr_applied
    m["sr_failed_chunks"] = failed
    m["sr_s"] = sr_wall
    m["audio_url"] = f"/api/jobs/{args.job_id}/download"
    m["final_sample_rate"] = 48000
    m["finished_ts"] = time.time()
    m["finished_at"] = _now()
    m["stage_label"] = (
        f"Audiobook concluído em 48000 Hz ({'SR neural' if sr_applied else f'SR parcial ({failed} blocos via soxr)'})"
        f" · versão sem SR também disponível"
    )
    st = dict(m.get("stats") or {})
    st["sr_s"] = sr_wall
    st["sr_applied"] = sr_applied
    m["stats"] = st
    save_m(m)

    if args.compress_flac or args.compress_m4a:
        from app.compression import compress_master_file
        fmts = (["flac"] if args.compress_flac else []) + (["m4a"] if args.compress_m4a else [])
        print(f"[finalize] Comprimindo masters ({fmts})...", flush=True)
        for wp in [jdir / "audiobook.wav", no_sr_path]:
            if wp.is_file():
                res = compress_master_file(wp, fmts, m4a_bitrate=args.compress_bitrate)
                print(f"[finalize] compress {wp.name}: {res}", flush=True)

    if not m.get("keep_warm"):
        fluid_runtime.unload_models(None)
    print(f"[finalize] CONCLUÍDO! sr_applied={sr_applied}, failed={failed}/{total_w}, SR levou {sr_wall/60:.1f}min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
