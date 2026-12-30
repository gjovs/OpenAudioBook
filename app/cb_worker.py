"""Isolated Chatterbox TTS worker subprocess.

Runs in its own process so Windows/OS reclaims 100% of GPU/CPU memory on exit.
Uses FastT3Decoder (CUDA Graph + StaticCache) to lift T3 from ~19 tok/s to
~79 tok/s in fp16 (KL ~1e-5 vs fp32) or ~39 tok/s in exact fp32, while keeping
VRAM peak around ~3 GiB (far below WDDM paging threshold on 6 GB GPUs).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import soundfile as sf
import torch

from . import config


def emit(obj: dict) -> None:
    print(json.dumps(obj, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    args = parser.parse_args()

    job_dir = Path(args.job_dir)
    payload = json.loads((job_dir / "cb_payload.json").read_text(encoding="utf-8"))
    precision = payload.get("precision", "fp16")
    weight_dtype = torch.float16 if precision == "fp16" else torch.float32

    sys.path.insert(0, str(config.CB_VENDOR_DIR))
    sys.path.insert(0, str(config.PROJECT_ROOT))

    from chatterbox.tts import ChatterboxTTS
    from app.t3_fast import FastT3Decoder

    t_load0 = time.perf_counter()
    model = ChatterboxTTS.from_local(config.CB_CKPT_DIR, "cuda")
    ref_wav = payload.get("ref_wav") or str(config.DEFAULT_REF_WAV)
    exaggeration = float(payload.get("exaggeration", 0.5))
    model.prepare_conditionals(ref_wav, exaggeration=exaggeration)

    decoder = FastT3Decoder(model.t3, weight_dtype=weight_dtype, max_cache_len=1536)
    model.t3.inference = decoder.inference
    # Warmup graph capture with a tiny sentence so segment 0 is measured clean.
    _ = model.generate("Olá.", audio_prompt_path=None, exaggeration=exaggeration, language_id="pt")
    torch.cuda.synchronize()
    t_ready = time.perf_counter() - t_load0
    emit({"type": "ready", "load_s": round(t_ready, 2), "precision": precision, "t3_target_dtype": str(weight_dtype)})

    segments = payload["segments"]
    total_wall_s = 0.0
    total_audio_s = 0.0
    total_tokens = 0
    total_t3_s = 0.0

    for seg in segments:
        idx = int(seg["index"])
        out_wav = job_dir / "segments" / f"seg_{idx:04d}.wav"
        out_wav.parent.mkdir(parents=True, exist_ok=True)

        orig_t3 = decoder.inference
        counter = {"t3_s": 0.0, "toks": 0}

        def timed_t3(**kw):
            t0 = time.perf_counter()
            r = orig_t3(**kw)
            torch.cuda.synchronize()
            counter["t3_s"] += time.perf_counter() - t0
            counter["toks"] += int(r.shape[-1])
            return r

        model.t3.inference = timed_t3
        torch.manual_seed(int(seg.get("seed", 42)) + idx)
        t0 = time.perf_counter()
        try:
            wav = model.generate(
                seg["text_ptbr"],
                audio_prompt_path=None,
                exaggeration=exaggeration,
                cfg_weight=float(payload.get("cfg_weight", 0.5)),
                temperature=float(payload.get("temperature", 0.8)),
                language_id="pt",
            )
            torch.cuda.synchronize()
            gen_s = time.perf_counter() - t0
            arr = wav.squeeze(0).detach().float().cpu().numpy()
            from app.mastering import master_waveform
            arr = master_waveform(arr, model.sr)
            sf.write(str(out_wav), arr, model.sr)
            audio_s = len(arr) / model.sr
            total_wall_s += gen_s
            total_audio_s += audio_s
            total_tokens += counter["toks"]
            total_t3_s += counter["t3_s"]
            emit({
                "type": "segment_done",
                "index": idx,
                "wav": str(out_wav),
                "gen_s": round(gen_s, 3),
                "audio_s": round(audio_s, 3),
                "t3_s": round(counter["t3_s"], 3),
                "t3_tok_s": round(counter["toks"] / max(counter["t3_s"], 1e-6), 1),
                "rtfx": round(audio_s / max(gen_s, 1e-6), 3),
                "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
            })
        except Exception as e:
            emit({"type": "segment_error", "index": idx, "error": str(e)})
            raise
        finally:
            model.t3.inference = orig_t3

    emit({
        "type": "done",
        "total_wall_s": round(total_wall_s, 3),
        "total_audio_s": round(total_audio_s, 3),
        "avg_t3_tok_s": round(total_tokens / max(total_t3_s, 1e-6), 1),
        "rtfx": round(total_audio_s / max(total_wall_s, 1e-6), 3),
    })


if __name__ == "__main__":
    main()
