"""Measure local inference throughput and VRAM on the default Magpie pipeline.

Usage:
    .venv/Scripts/python.exe scripts/benchmark.py [--tts-only]
"""

import argparse
import io
import json
import sys
import time
import wave
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import config
from app.engines import MagpieRuntime


def gpu_snapshot():
    import subprocess
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip()
    except Exception:
        return "n/a"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tts-only", action="store_true")
    args = parser.parse_args()

    rt = MagpieRuntime()
    print("Starting/attaching to persistent NeMo-Speech server (UMA off, KV cache on)...")
    t0 = time.perf_counter()
    rt.ensure_running()
    print(f"Server ready in {time.perf_counter() - t0:.2f}s | GPU: {gpu_snapshot()}")

    # Warmup
    rt.synthesize_magpie("Olá, mundo.", Path(config.DATA_DIR) / "bench_warm.wav", voice="sofia")
    (Path(config.DATA_DIR) / "bench_warm.wav").unlink(missing_ok=True)

    text_ptbr = (
        "O velho farol iluminava as noites silenciosas da pequena vila costeira. "
        "Quando a maré subia, as crianças corriam para a areia com seus barquinhos de papel, "
        "e os pescadores contavam histórias antigas junto ao fogo."
    )
    runs = []
    for i in range(3):
        out_wav = Path(config.DATA_DIR) / f"bench_{i}.wav"
        synth_s, dur = rt.synthesize_magpie(text_ptbr, out_wav, voice="sofia")
        rtfx = dur / synth_s
        runs.append({"synth_s": round(synth_s, 3), "audio_s": round(dur, 2), "rtfx": round(rtfx, 2)})
        print(f"Run {i + 1}: synth={synth_s:.2f}s -> audio={dur:.2f}s | RTFx={rtfx:.2f}x")
        out_wav.unlink(missing_ok=True)

    summary = {"tts_warm_runs": runs, "gpu_after": gpu_snapshot()}

    if not args.tts_only:
        en = (
            "The old lighthouse shone over the silent coastal village at night. "
            "When the tide rose, the children ran down to the sand with their paper boats."
        )
        # warmup translation
        rt.translate("Hello there, how are you?", src="en", dst="pt-BR")
        tr_times = []
        for _ in range(3):
            t = time.perf_counter()
            out = rt.translate(en, src="en", dst="pt-BR")
            tr_times.append(time.perf_counter() - t)
        summary["translate_en_to_ptbr_ms"] = [round(t * 1000, 1) for t in tr_times]
        summary["sample_translation"] = out
        print(f"Translation warm latency (ms): {summary['translate_en_to_ptbr_ms']}")
        print(f"Sample: {out}")

    print("\nSummary JSON:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
