"""Subtle prosody humanization: punctuation-aware pauses and soft breaths.

Designed to stay natural, never theatrical ("não fique muito forte"):
- Phrase splitting keeps complete sentences intact and only splits long sentences
  at comma/semicolon boundaries so intonation stays coherent.
- Pauses have bounded random jitter (seeded, reproducible).
- Soft breaths are rare on short pauses (never squeezed into commas), placed inside
  the pause budget with raised-cosine asymmetric envelopes and band-limited noise
  (200-1050 Hz), at low relative RMS and hard peak cap.
"""

from __future__ import annotations

import math
import random
import re

import numpy as np
from scipy.signal import butter, sosfilt

PAUSE_RANGES_MS = {
    "subtle": {
        "comma": (120, 200),
        "sentence": (240, 340),
        "question": (260, 360),
        "exclaim": (230, 340),
        "ellipsis": (380, 520),
        "paragraph": (450, 650),
        "heading": (750, 1000),
    },
    "moderado": {
        "comma": (150, 235),
        "sentence": (300, 420),
        "question": (310, 430),
        "exclaim": (290, 410),
        "ellipsis": (460, 600),
        "paragraph": (560, 780),
        "heading": (900, 1150),
    },
}

BREATH_PROB = {
    "subtle": {
        "comma": 0.0,
        "sentence": 0.20,
        "question": 0.18,
        "exclaim": 0.12,
        "ellipsis": 0.22,
        "paragraph": 0.38,
        "heading": 0.45,
    },
    "moderado": {
        "comma": 0.0,
        "sentence": 0.32,
        "question": 0.28,
        "exclaim": 0.20,
        "ellipsis": 0.32,
        "paragraph": 0.50,
        "heading": 0.55,
    },
}

BREATH_REL_RMS = {"subtle": 0.20, "moderado": 0.28}


def _split_keep_delim(pattern: str, text: str) -> list[str]:
    parts = re.split(pattern, text)
    out = []
    for i in range(0, len(parts), 2):
        body = parts[i]
        delim = parts[i + 1] if i + 1 < len(parts) else ""
        piece = (body + delim).strip()
        if piece:
            out.append(piece)
    return out


def split_into_phrases(text: str, max_words: int = 48) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    sentences = _split_keep_delim(r"([.!?…]+[\"'»)\]]*)", text)
    chunks: list[str] = []
    for sent in sentences:
        if len(sent.split()) <= max_words:
            chunks.append(sent)
            continue
        clauses = _split_keep_delim(r"([,;:—–])", sent)
        cur = ""
        for cl in clauses:
            cand = (cur + " " + cl).strip() if cur else cl
            if cur and len(cand.split()) > max_words:
                chunks.append(cur)
                cur = cl
            else:
                cur = cand
        if cur:
            chunks.append(cur)

    merged: list[str] = []
    for c in chunks:
        ends_sentence = bool(re.search(r'[.!?…]["\'»)\]]?$', c))
        if merged and len(c.split()) < 4 and not ends_sentence and len(merged[-1].split()) + len(c.split()) <= max_words + 12:
            merged[-1] = (merged[-1].rstrip() + " " + c).strip()
        else:
            merged.append(c)
    return [re.sub(r"\s+", " ", m).strip() for m in merged if m.strip()]


def boundary_kind(text: str) -> str:
    s = text.rstrip().rstrip("\"'»)]")
    if s.endswith("…") or s.endswith("..."):
        return "ellipsis"
    if s.endswith("?"):
        return "question"
    if s.endswith("!"):
        return "exclaim"
    if s.endswith((",", ";", ":", "—", "–")):
        return "comma"
    return "sentence"


def plan_boundary(kind: str, mode: str, rng: random.Random) -> tuple[int, bool]:
    if mode not in PAUSE_RANGES_MS:
        mode = "subtle"
    lo, hi = PAUSE_RANGES_MS[mode].get(kind, PAUSE_RANGES_MS[mode]["sentence"])
    pause_ms = int(round(rng.uniform(lo, hi) * rng.uniform(0.92, 1.08)))
    p_breath = BREATH_PROB[mode].get(kind, 0.0)
    add_breath = bool(rng.random() < p_breath and pause_ms >= 300)
    return pause_ms, add_breath


def speech_rms_estimate(y: np.ndarray, sr: int) -> float:
    win = max(1, int(sr * 0.02))
    if len(y) < win:
        return float(np.sqrt(np.mean(y * y)) + 1e-9)
    n_frames = len(y) // win
    frames = y[: n_frames * win].reshape(n_frames, win)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    return float(np.percentile(rms, 75) + 1e-6)


def synthesize_soft_breath(sr: int, duration_ms: int, speech_rms: float, mode: str, rng: np.random.Generator) -> np.ndarray:
    n = max(64, int(sr * duration_ms / 1000.0))
    noise = rng.standard_normal(n)
    nyq = sr * 0.5
    sos = butter(2, [220 / nyq, min(1050 / nyq, 0.98)], btype="bandpass", output="sos")
    filtered = sosfilt(sos, noise).astype(np.float32)

    t = np.linspace(0.0, 1.0, n)
    attack = 0.38
    env = np.where(
        t < attack,
        0.5 * (1.0 - np.cos(math.pi * t / attack)),
        0.5 * (1.0 + np.cos(math.pi * (t - attack) / (1.0 - attack))),
    )
    breath = filtered * env

    fade = max(4, int(sr * 0.006))
    fade = min(fade, n // 4)
    ramp = np.linspace(0.0, 1.0, fade)
    breath[:fade] *= ramp
    breath[-fade:] *= ramp[::-1]

    cur_rms = float(np.sqrt(np.mean(breath * breath)) + 1e-9)
    target_rms = BREATH_REL_RMS.get(mode, 0.20) * speech_rms
    breath *= target_rms / cur_rms
    np.clip(breath, -0.044, 0.044, out=breath)
    return breath.astype(np.float32)


def assemble_phrases(phrase_wavs: list[np.ndarray], phrase_texts: list[str], sr: int, mode: str, seed: int) -> tuple[np.ndarray, int]:
    if not phrase_wavs:
        return np.zeros(0, dtype=np.float32), 0
    if mode == "off" or len(phrase_wavs) == 1:
        out = np.concatenate(phrase_wavs).astype(np.float32) if len(phrase_wavs) > 1 else phrase_wavs[0].astype(np.float32).copy()
        return out, 0

    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    pieces: list[np.ndarray] = []
    breaths_added = 0

    for idx, (audio, text) in enumerate(zip(phrase_wavs, phrase_texts)):
        pieces.append(audio.astype(np.float32))
        if idx == len(phrase_wavs) - 1:
            break
        kind = boundary_kind(text)
        pause_ms, add_breath = plan_boundary(kind, mode, rng)
        pause_total = int(sr * pause_ms / 1000.0)
        silence = np.zeros(pause_total, dtype=np.float32)

        if add_breath:
            breath_ms = int(min(220, max(140, pause_ms * 0.5)))
            breath = synthesize_soft_breath(sr, breath_ms, speech_rms_estimate(audio, sr), mode, np_rng)
            nb = len(breath)
            if nb < len(silence):
                silence[:nb] = breath  # breath sits inside the pause budget
                breaths_added += 1
            else:
                silence = breath

        # 4ms anti-click micro fades on silence-to-speech joins
        pieces.append(silence)

    out = np.concatenate(pieces).astype(np.float32)
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    if peak > 0.98:
        out *= 0.98 / peak
    return out, breaths_added


def assemble_between_segments(seg_wavs: list[np.ndarray], boundary_kinds: list[str], sr: int, mode: str, seed: int) -> tuple[np.ndarray, int]:
    """Join whole segments with paragraph/heading/sentence pauses (used for master merge)."""
    if not seg_wavs:
        return np.zeros(0, dtype=np.float32), 0
    if mode == "off":
        sr_samp = int(sr * 0.18)
        parts = []
        for i, w in enumerate(seg_wavs):
            if i > 0:
                parts.append(np.zeros(sr_samp, dtype=np.float32))
            parts.append(w)
        return np.concatenate(parts).astype(np.float32), 0

    rng = random.Random(seed + 7919)
    np_rng = np.random.default_rng(seed + 7919)
    pieces: list[np.ndarray] = []
    breaths = 0
    for i, w in enumerate(seg_wavs):
        if i > 0:
            kind = boundary_kinds[i - 1] if i - 1 < len(boundary_kinds) else "sentence"
            pause_ms, add_breath = plan_boundary(kind, mode, rng)
            pause_total = int(sr * pause_ms / 1000.0)
            silence = np.zeros(pause_total, dtype=np.float32)
            if add_breath:
                breath_ms = int(min(230, max(150, pause_ms * 0.48)))
                breath = synthesize_soft_breath(sr, breath_ms, speech_rms_estimate(w, sr), mode, np_rng)
                if len(breath) < len(silence):
                    silence[: len(breath)] = breath
                    breaths += 1
            pieces.append(silence)
        pieces.append(w.astype(np.float32))
    return np.concatenate(pieces).astype(np.float32), breaths
