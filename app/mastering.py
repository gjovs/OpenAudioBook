"""Lightweight broadcast-style mastering for smooth, spike-free audiobook audio.

Pure numpy/scipy DSP (runs in milliseconds per segment on CPU):
1. DC offset removal.
2. Active-speech RMS loudness normalization per segment (consistent volume from
   first to last chapter without pumping pauses or breaths).
3. Gentle RMS soft compressor (ratio ~2.5:1 above threshold, attack/release smoothing).
4. Lookahead peak limiter (hard ceiling below 0 dBFS, no clipping or overshoot),
   applied again after neural super-resolution.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d


def _active_speech_rms(y: np.ndarray, sr: int) -> float:
    win = max(64, int(sr * 0.025))
    if len(y) < win:
        rms = float(np.sqrt(np.mean(y * y))) if len(y) else 0.0
        return max(rms, 1e-6)
    n = len(y) // win
    rms = np.sqrt(np.mean(y[: n * win].reshape(n, win) ** 2, axis=1))
    thresh = max(float(np.max(rms)) * 0.12, 1e-4)
    active = rms[rms >= thresh]
    if len(active) == 0:
        active = rms
    return float(np.sqrt(np.mean(active * active)) + 1e-6)


def smooth_envelope(y: np.ndarray, sr: int, win_ms: float = 15.0, hop_ms: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    win = max(16, int(sr * win_ms / 1000.0))
    hop = max(4, int(sr * hop_ms / 1000.0))
    n_frames = max(1, (len(y) - win) // hop + 1)
    # Vectorized strided sliding window view for RMS computation (no copy of full frames)
    from numpy.lib.stride_tricks import sliding_window_view
    sw = sliding_window_view(y, win)
    rms = np.sqrt(np.mean(sw[::hop][:n_frames] ** 2, axis=1) + 1e-10)
    frame_pos = np.arange(n_frames) * hop + win / 2.0
    sample_pos = np.arange(len(y))
    interp_rms = np.interp(sample_pos, frame_pos, rms)
    return interp_rms, sample_pos


def limit_peaks(y: np.ndarray, sr: int, ceiling: float = 0.89) -> np.ndarray:
    if len(y) == 0:
        return y.astype(np.float32)
    y = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=ceiling, neginf=-ceiling)
    abs_y = np.abs(y)
    lookahead = max(8, int(sr * 0.004))
    peak_env = maximum_filter1d(abs_y, size=2 * lookahead + 1, mode="nearest")
    required_gain = np.minimum(1.0, ceiling / np.maximum(peak_env, 1e-9))
    # Smooth release over ~40 ms so gain recovery never sounds stepped
    release_samples = max(lookahead * 2, int(sr * 0.04))
    smooth_gain = minimum_filter1d(required_gain, size=release_samples, mode="nearest")
    # Forward one-pole smoothing to avoid abrupt gain jumps
    out = y * smooth_gain.astype(np.float32)
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    if peak > ceiling:
        out *= ceiling / peak
    return out


def master_waveform(y: np.ndarray, sr: int, target_rms: float = 0.115, ratio: float = 2.4) -> np.ndarray:
    if len(y) == 0:
        return y.astype(np.float32)
    y = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0).copy()
    if len(y) == 0:
        return y
    y -= float(np.mean(y))

    # 1. Loudness match across segments using active-speech RMS
    srms = _active_speech_rms(y, sr)
    gain = float(np.clip(target_rms / srms, 0.05, 10.0))
    y *= gain

    # 2. Gentle RMS compressor above soft threshold
    env, _ = smooth_envelope(y, sr)
    threshold = 0.30
    # Below threshold gain stays 1.0; above threshold compress excess peaks
    gr = np.where(env > threshold, (threshold / np.maximum(env, 1e-6)) ** (1.0 - 1.0 / ratio), 1.0).astype(np.float32)
    # Smooth gain reduction envelope via window average to avoid distortion
    smooth_n = max(3, int(sr * 0.02))
    gr_smooth = np.convolve(gr, np.ones(smooth_n, dtype=np.float32) / smooth_n, mode="same")
    # Never reduce gain on quiet samples that got smoothed from loud neighbors at segment edges
    gr_smooth = np.clip(gr_smooth, 0.5, 1.0)
    y *= gr_smooth

    # 3. Lookahead limiter to guarantee no clipping/spikes above ceiling
    return limit_peaks(y, sr, ceiling=0.89)


def resample_mastered(y: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    import soxr

    if orig_sr == target_sr:
        out = y.astype(np.float32)
    else:
        out = soxr.resample(y, orig_sr, target_sr, quality="VHQ").astype(np.float32)
    return limit_peaks(out, target_sr, ceiling=0.89)


def stitch_sr_chunks(
    y: np.ndarray,
    sr_in: int,
    sr_out: int,
    chunk_fn,
    chunk_sec: float = 240.0,
    overlap_sec: float = 1.0,
    on_progress=None,
    work_dir=None,
) -> tuple[np.ndarray, int]:
    """Run chunk_fn(in_wav_path, out_wav_path) -> (out_arr, out_sr) per overlapping chunk.

    Overlaps in input by overlap_sec and equal-power crossfades outputs so seams are smooth.
    Returns (stitched_audio, failed_chunk_count).
    """
    import soundfile as sf

    total = len(y)
    if total == 0:
        return np.zeros(0, dtype=np.float32), 0
    ov = max(1, int(overlap_sec * sr_in))
    step = max(ov + 1, int(chunk_sec * sr_in))
    starts = list(range(0, total, step))
    if starts and total - starts[-1] < ov * 2 and len(starts) > 1:
        starts.pop()
    n_chunks = len(starts)
    work_dir = Path(work_dir) if work_dir else None
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)

    pieces: list[np.ndarray] = []
    failed = 0
    tmp_in = work_dir / "sr_chunk_in.wav" if work_dir else None
    tmp_out = work_dir / "sr_chunk_out.wav" if work_dir else None

    for idx, s in enumerate(starts):
        e = min(total, s + step + ov)
        seg = y[s:e]
        out_arr = None
        out_sr = sr_out
        if chunk_fn is not None and tmp_in is not None:
            try:
                sf.write(str(tmp_in), seg, sr_in, subtype="PCM_16")
                out_arr, out_sr = chunk_fn(tmp_in, tmp_out)
                if out_arr is None or len(out_arr) == 0 or not np.all(np.isfinite(out_arr)):
                    out_arr = None
            except Exception:
                out_arr = None
        if out_arr is None:
            import soxr
            out_arr = soxr.resample(seg, sr_in, sr_out, quality="VHQ").astype(np.float32)
            out_sr = sr_out
            failed += 1
        pieces.append(np.asarray(out_arr, dtype=np.float32))
        if on_progress is not None:
            on_progress(idx + 1, n_chunks)

    cross_n = max(1, int(overlap_sec * sr_out))
    merged = pieces[0]
    for nxt in pieces[1:]:
        n_ov = min(cross_n, len(merged), len(nxt))
        if n_ov <= 0:
            merged = np.concatenate([merged, nxt])
            continue
        # Equal-power crossfade for smooth overlap of correlated speech
        t = np.linspace(0.0, np.pi / 2, n_ov, dtype=np.float32)
        fade_out = np.cos(t)
        fade_in = np.sin(t)
        blended = merged[-n_ov:] * fade_out + nxt[:n_ov] * fade_in
        merged = np.concatenate([merged[:-n_ov], blended, nxt[n_ov:]])
    return merged, failed
