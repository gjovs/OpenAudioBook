import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from app.mastering import resample_wav_file, stitch_sr_wav_file


class TestStreamingMaster(unittest.TestCase):
    def test_resample_wav_file_preserves_duration_and_limits_peaks(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            sr = 24000
            t = np.arange(int(sr * 7.3)) / sr
            y = (0.2 * np.sin(2 * np.pi * 220 * t) * (1.0 + 0.5 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)
            in_w = d / "in.wav"
            out_w = d / "out.wav"
            sf.write(str(in_w), y, sr, subtype="PCM_16")
            resample_wav_file(in_w, out_w, target_sr=48000, chunk_sec=1.7, overlap_sec=0.08)
            info = sf.info(str(out_w))
            self.assertEqual(info.samplerate, 48000)
            self.assertAlmostEqual(info.duration, 7.3, delta=0.05)
            arr, _ = sf.read(str(out_w), dtype="float32")
            self.assertLessEqual(float(np.max(np.abs(arr))), 0.90)

    def test_sr_streaming_checkpoint_skips_successes_and_retries_failures(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            sr = 24000
            t = np.arange(int(sr * 9.1)) / sr
            y = (0.25 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
            in_w = d / "master24.wav"
            out_w = d / "master_sr.wav"
            sf.write(str(in_w), y, sr, subtype="PCM_16")

            calls = []
            fail_once = {"idx": None}

            def fake_sr(in_p, out_p):
                idx = int(Path(in_p).stem.split("_")[-1])
                calls.append(idx)
                if fail_once["idx"] is not None and idx == fail_once["idx"]:
                    raise RuntimeError("simulated OOM")
                arr, _ = sf.read(str(in_p), dtype="float32")
                # identity upsample factor 2 (nearest) to mimic 24k -> 48k
                up = np.repeat(arr, 2).astype(np.float32)
                sf.write(str(out_p), up, 48000, subtype="PCM_16")
                return up, 48000

            fail_once["idx"] = 2
            failed, total_w = stitch_sr_wav_file(
                in_w, out_w, 48000, fake_sr,
                chunk_sec=2.0, overlap_sec=0.2, work_dir=d / "srw", max_retries=0,
            )
            self.assertEqual(failed, 1)
            self.assertGreater(total_w, 2)
            cached = sorted((d / "srw" / "blocks").glob("block_*.wav"))
            self.assertEqual(len(cached), total_w - 1)

            calls.clear()
            fail_once["idx"] = None
            failed2, total_w2 = stitch_sr_wav_file(
                in_w, out_w, 48000, fake_sr,
                chunk_sec=2.0, overlap_sec=0.2, work_dir=d / "srw", max_retries=0,
            )
            self.assertEqual(failed2, 0)
            self.assertEqual(total_w2, total_w)
            self.assertEqual(calls, [2])  # only missing block recomputed
            info = sf.info(str(out_w))
            self.assertAlmostEqual(info.duration, 9.1, delta=0.05)


if __name__ == "__main__":
    unittest.main()
