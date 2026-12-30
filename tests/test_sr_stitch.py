import tempfile
import unittest
from pathlib import Path

import numpy as np
import soxr
import soundfile as sf

from app.mastering import stitch_sr_chunks


class TestSrStitchChunks(unittest.TestCase):
    def _sine(self, sr=24000, dur_s=50.0, freq=440.0):
        t = np.arange(int(sr * dur_s), dtype=np.float32) / sr
        return 0.1 * np.sin(2 * np.pi * freq * t).astype(np.float32)

    def test_overlap_stitch_matches_expected_length_and_progress(self):
        y = self._sine(sr=24000, dur_s=50.0)
        calls = []

        def fake_sr(in_p, out_p):
            arr, sr = sf.read(str(in_p), dtype="float32")
            up = soxr.resample(arr, sr, 48000, quality="HQ")
            sf.write(str(out_p), up, 48000, subtype="PCM_16")
            return up, 48000

        prog = []
        with tempfile.TemporaryDirectory() as td:
            out, failed = stitch_sr_chunks(
                y, 24000, 48000, fake_sr,
                chunk_sec=12.0, overlap_sec=1.0,
                on_progress=lambda i, n: prog.append((i, n)),
                work_dir=Path(td),
            )
        expected = len(y) * 2
        self.assertEqual(failed, 0)
        self.assertLess(abs(len(out) - expected), int(1.5 * 48000))
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertEqual(prog[-1], (prog[-1][1], prog[-1][1]))
        self.assertGreater(len(prog), 2)

    def test_failed_or_nan_chunk_falls_back_to_soxr_without_crashing(self):
        y = self._sine(sr=24000, dur_s=40.0)
        state = {"calls": 0}

        def flaky_sr(in_p, out_p):
            state["calls"] += 1
            arr, sr = sf.read(str(in_p), dtype="float32")
            if state["calls"] == 1:
                raise RuntimeError("timeout simulado no SR")
            if state["calls"] == 2:
                return np.full(1000, np.nan, dtype=np.float32), 48000
            up = soxr.resample(arr, sr, 48000, quality="HQ")
            return up, 48000

        with tempfile.TemporaryDirectory() as td:
            out, failed = stitch_sr_chunks(y, 24000, 48000, flaky_sr, chunk_sec=10.0, overlap_sec=0.5, work_dir=Path(td))
        self.assertEqual(failed, 2)
        self.assertTrue(np.all(np.isfinite(out)))
        expected = len(y) * 2
        self.assertLess(abs(len(out) - expected), int(1.0 * 48000))


if __name__ == "__main__":
    unittest.main()


class TestFluidOptionsOptimizations(unittest.TestCase):
    def test_sr_uses_16s_window_option_and_scaled_timeout(self):
        from unittest.mock import patch
        import base64
        from app.fluid_runtime import fluid_runtime

        captured = {}
        with tempfile.TemporaryDirectory() as td:
            in_p = Path(td) / "in.wav"
            out_p = Path(td) / "out.wav"
            arr = np.zeros(24000 * 2, dtype=np.float32)
            sf.write(str(in_p), arr, 24000, subtype="PCM_16")
            sf.write(str(out_p), np.zeros(48000, dtype=np.float32), 48000, subtype="PCM_16")
            b64 = base64.b64encode(out_p.read_bytes()).decode()

            class FakeResp:
                status_code = 200
                def json(self):
                    return {"audio": b64}

            def fake_post(url, json=None, timeout=None):
                captured["json"] = json
                captured["timeout"] = timeout
                return FakeResp()

            with patch.object(fluid_runtime, "ensure_running"), patch.object(fluid_runtime.session, "post", side_effect=fake_post):
                fluid_runtime.super_resolve_48k(in_p, Path(td) / "o.wav")
        self.assertEqual(captured["json"]["request"]["options"]["audio_chunk_duration_sec"], 16.0)
        self.assertEqual(captured["timeout"][0], 10.0)
        self.assertGreaterEqual(captured["timeout"][1], 600.0)
