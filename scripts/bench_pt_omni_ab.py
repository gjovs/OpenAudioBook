"""Reproducible A/B benchmark: PyTorch FP16 eager vs manual CUDA Graphs (run inside isolated omni-venv)."""
import argparse
import json
import sys
import time
from pathlib import Path

import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pt_omni_graph_runner import OmniGraphRunner  # noqa: E402
from omnivoice import OmniVoice  # noqa: E402
from app.prosody import split_into_phrases  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--ref-wav", required=True)
    ap.add_argument("--ref-text", required=True)
    ap.add_argument("--manifest", required=True, help="Manifest JSON with translated text_ptbr segments")
    ap.add_argument("--out", default="data/pt_ab_results")
    ap.add_argument("--phrases", type=int, default=16)
    args = ap.parse_args()

    model = OmniVoice.from_pretrained(args.weights, dtype=torch.float16, device_map="cuda:0", attn_implementation="sdpa", use_kernels=False)
    model.eval()
    ref_text = Path(args.ref_text).read_text(encoding="utf-8").strip()
    vp = model.create_voice_clone_prompt(ref_audio=args.ref_wav, ref_text=ref_text)

    man = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    texts = []
    for s in man["segments"][:12]:
        t = s.get("text_ptbr") or s.get("orig_text") or ""
        if len(t.split()) >= 15:
            texts.extend(split_into_phrases(t, max_words=32))
    phrases = texts[: args.phrases]

    configs = [
        ("pt_eager_b1", dict(use_graph=False, batch_size=1)),
        ("pt_graph_b1", dict(use_graph=True, batch_size=1)),
        ("pt_graph_b2", dict(use_graph=True, batch_size=2)),
        ("pt_graph_b4", dict(use_graph=True, batch_size=4)),
    ]
    summary = []
    for name, kw in configs:
        runner = OmniGraphRunner(model, bucket_step=64)
        for label in ("cold_buckets", "warm_buckets"):
            runner.tts_model_s = runner.tts_post_s = 0.0
            t0 = time.perf_counter()
            wavs = runner.generate_batch(phrases, vp, speed=1.0, num_step=32, use_graph=kw["use_graph"], batch_size=kw["batch_size"])
            wall = time.perf_counter() - t0
            out_dir = Path(args.out) / f"{name}_{label}"
            out_dir.mkdir(parents=True, exist_ok=True)
            for i, w in enumerate(wavs):
                sf.write(str(out_dir / f"ph_{i:02d}.wav"), w, model.sampling_rate)
            aud_s = sum(len(w) / model.sampling_rate for w in wavs)
            row = {"name": name, "pass": label, "wall_s": round(wall, 2), "audio_s": round(aud_s, 1), "rtfx": round(aud_s / wall, 2)}
            summary.append(row)
            print(row, flush=True)
            if not kw["use_graph"]:
                break
    Path(args.out, "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
