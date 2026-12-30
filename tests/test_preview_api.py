import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from fastapi import HTTPException

from app import server


class TestProfilePreviewApi(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.tmp_dir = Path(self.td.name)
        self.patcher = patch.object(server, "PREVIEW_DIR", self.tmp_dir / "previews")
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def _fake_synth(self, text, out_wav, **kwargs):
        sr = 24000
        speed = float(kwargs.get("speed") or 1.0)
        dur = 10.0 / speed
        t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
        tone = 0.1 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
        Path(out_wav).parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_wav), tone, sr, subtype="PCM_16")
        return 0.5, dur, sr

    def test_preview_generates_caches_and_serves_wav_and_speed(self):
        calls = []
        def side_effect(text, out_wav, **kwargs):
            calls.append(kwargs)
            return self._fake_synth(text, out_wav, **kwargs)

        with patch.object(server.fluid_runtime, "synthesize_omnivoice", side_effect=side_effect), \
             patch.object(server.jobs, "is_any_job_running", return_value=False):
            d1 = server.generate_profile_preview("sofia_natural", speed=1.0)
            self.assertFalse(d1["cached"])
            self.assertAlmostEqual(d1["duration_s"], 10.0, places=1)
            self.assertGreater(d1["wpm"], 120)
            self.assertEqual(calls[0]["speed"], 1.0)
            self.assertEqual(calls[0]["preset_name"], "sofia_natural")
            self.assertEqual(calls[0]["seed"], 7)

            cached = server.generate_profile_preview("sofia_natural", speed=1.0)
            self.assertTrue(cached["cached"])
            self.assertEqual(len(calls), 1)

            d_fast = server.generate_profile_preview("sofia_natural", speed=1.2)
            self.assertAlmostEqual(d_fast["duration_s"], 10.0 / 1.2, places=1)
            self.assertGreater(d_fast["wpm"], d1["wpm"])

            name = Path(d1["audio_url"]).name
            resp = server.get_profile_preview_wav(name)
            self.assertEqual(resp.media_type, "audio/wav")
            self.assertTrue(Path(resp.path).is_file())
            self.assertGreater(Path(resp.path).stat().st_size, 10000)

            rref = server.get_profile_reference_audio("sofia_natural")
            self.assertTrue(Path(rref.path).is_file())

    def test_preview_blocks_when_job_running(self):
        with patch.object(server.jobs, "is_any_job_running", return_value=True):
            with self.assertRaises(HTTPException) as ctx:
                server.generate_profile_preview("sofia_natural", speed=1.0)
            self.assertEqual(ctx.exception.status_code, 409)

    def test_preview_validation_and_unknown_profile(self):
        with self.assertRaises(HTTPException) as c1:
            server.generate_profile_preview("nao_existe", speed=1.0)
        self.assertEqual(c1.exception.status_code, 404)
        with self.assertRaises(HTTPException) as c2:
            server.generate_profile_preview("sofia_natural", speed=2.5)
        self.assertEqual(c2.exception.status_code, 400)
        with self.assertRaises(HTTPException):
            server.get_profile_preview_wav("../evil.wav")


if __name__ == "__main__":
    unittest.main()
