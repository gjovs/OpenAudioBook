import unittest

import numpy as np

from app.mastering import limit_peaks, master_waveform, resample_mastered


def synth_speech_like(sr: int = 24000, seconds: float = 4.0, scale: float = 1.0, spike: bool = False) -> np.ndarray:
    t = np.arange(int(sr * seconds), dtype=np.float32) / sr
    # Harmonic vowel-like signal with syllabic amplitude modulation and quiet gaps
    env = (0.5 + 0.5 * np.sin(2 * np.pi * 4.5 * t)) ** 2
    gate = (np.sin(2 * np.pi * 0.8 * t) > -0.3).astype(np.float32)
    sig = (np.sin(2 * np.pi * 150 * t) + 0.5 * np.sin(2 * np.pi * 300 * t) + 0.25 * np.sin(2 * np.pi * 450 * t))
    out = (sig * env * gate * scale).astype(np.float32)
    if spike and len(out) > 5000:
        out[2000:2040] = 0.98 * scale / max(scale, 1e-6)
    return out


class TestMastering(unittest.TestCase):
    def test_loudness_consistent_and_peaks_capped(self):
        sr = 24000
        a = master_waveform(synth_speech_like(sr, 4.0, scale=0.35), sr)
        b = master_waveform(synth_speech_like(sr, 4.0, scale=1.4, spike=True), sr)
        rms_a = float(np.sqrt(np.mean(a * a)))
        rms_b = float(np.sqrt(np.mean(b * b)))
        self.assertLess(abs(rms_a - rms_b) / rms_a, 0.15)
        self.assertLessEqual(float(np.max(np.abs(a))), 0.89)
        self.assertLessEqual(float(np.max(np.abs(b))), 0.89)

    def test_resample_mastered_target_sr_and_ceiling(self):
        y = master_waveform(synth_speech_like(24000, 3.0, 1.0, spike=True), 24000)
        out = resample_mastered(y, 24000, 44100)
        self.assertEqual(len(out), int(round(len(y) * 44100 / 24000)))
        self.assertLessEqual(float(np.max(np.abs(out))), 0.89)

    def test_nan_safety(self):
        y = np.array([0.0, np.nan, np.inf, -np.inf, 0.5, -0.5], dtype=np.float32)
        out = limit_peaks(y, 24000)
        self.assertTrue(np.all(np.isfinite(out)))


if __name__ == "__main__":
    unittest.main()
