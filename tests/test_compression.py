import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from app.compression import compress_master_file, find_ffmpeg


class TestCompression(unittest.TestCase):
    def test_compress_flac_and_m4a_produces_valid_files(self):
        exe = find_ffmpeg()
        self.assertIsNotNone(exe, "ffmpeg via imageio-ffmpeg deve estar disponível")
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "audiobook.wav"
            sr = 48000
            t = np.arange(sr * 2) / sr
            y = (0.15 * np.sin(2 * np.pi * 240 * t)).astype(np.float32)
            sf.write(str(wav), y, sr, subtype="PCM_16")
            res = compress_master_file(wav, ["flac", "m4a"], m4a_bitrate="96k")
            self.assertEqual(res["errors"], {})
            flac_p = wav.with_suffix(".flac")
            m4a_p = wav.with_suffix(".m4a")
            self.assertTrue(flac_p.is_file() and flac_p.stat().st_size > 1000)
            self.assertTrue(m4a_p.is_file() and m4a_p.stat().st_size > 1000)
            info = sf.info(str(flac_p))
            self.assertEqual(info.samplerate, 48000)
            self.assertAlmostEqual(info.duration, 2.0, delta=0.01)
            self.assertEqual(m4a_p.read_bytes()[4:8], b"ftyp")

    def test_missing_wav_returns_error_dict_without_raising(self):
        res = compress_master_file(Path("nao_existe_12345.wav"), ["flac", "m4a"])
        self.assertIn("all", res["errors"])
        self.assertEqual(res["outputs"], {})


if __name__ == "__main__":
    unittest.main()
