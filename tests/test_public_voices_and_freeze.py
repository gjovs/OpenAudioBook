import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from fastapi import HTTPException

from app import server
from app.fluid_runtime import FluidVoiceRuntime
from app.voice_profiles import get_profile, list_profiles


class TestPublicBuiltinProfiles(unittest.TestCase):
    def test_three_new_public_clone_profiles_exist_with_files_and_transcripts(self):
        for pid in ("clara_livros", "lucia_clara"):
            p = get_profile(pid)
            self.assertIsNotNone(p, pid)
            self.assertEqual(p["kind"], "clone")
            self.assertTrue(p["builtin"])
            self.assertTrue(Path(p["ref_wav"]).is_file(), p["ref_wav"])
            info = sf.info(p["ref_wav"])
            self.assertGreaterEqual(info.duration, 4.0)
            self.assertLessEqual(info.duration, 13.0)
            self.assertGreater(len(p["ref_text"].split()), 8)

    def test_no_duplicate_profile_ids(self):
        ids = [p["id"] for p in list_profiles()]
        self.assertEqual(len(ids), len(set(ids)))


class TestPresetFallback(unittest.TestCase):
    def test_unknown_server_preset_falls_back_to_inline_voice_ref(self, tmp_path=None):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            rt = FluidVoiceRuntime()
            rt.cfg_path = Path(td) / "cfg.json"
            rt.cfg_path.write_text('{"models": [{"id": "omnivoice", "voice_presets": {"sofia_natural": {}}}]}', encoding="utf-8")
            out = Path(td) / "o.wav"
            sf.write(str(out), np.zeros(2400, dtype=np.float32), 24000, subtype="PCM_16")
            captured = {}

            class FakeResp:
                status_code = 200
                content = out.read_bytes()

            def fake_post(url, json=None, timeout=None):
                captured.update(json)
                return FakeResp()

            with patch.object(rt, "ensure_running"), patch.object(rt.session, "post", side_effect=fake_post):
                rt.synthesize_omnivoice("Olá mundo.", out, kind="clone", preset_name="preset_ausente", ref_wav="refs/x.wav", ref_text="texto ref")
            self.assertNotIn("voice", captured)
            self.assertEqual(captured["voice_ref"], str(Path("refs/x.wav").resolve()).replace("\\", "/"))
            self.assertEqual(captured["reference_text"], "texto ref")
            self.assertIn("speed", captured["options"])


class TestFreezeEndpointValidation(unittest.TestCase):
    def test_rejects_empty_or_invalid_instruct_and_blocks_when_busy(self):
        with patch.object(server.jobs, "is_any_job_running", return_value=False):
            with self.assertRaises(HTTPException) as c1:
                server.freeze_design_profile({"instruct": ""})
            self.assertEqual(c1.exception.status_code, 400)
            with self.assertRaises(HTTPException) as c2:
                server.freeze_design_profile({"instruct": "purple spaceship voice"})
            self.assertEqual(c2.exception.status_code, 400)
        with patch.object(server.jobs, "is_any_job_running", return_value=True):
            with self.assertRaises(HTTPException) as c3:
                server.freeze_design_profile({"instruct": "female, young adult"})
            self.assertEqual(c3.exception.status_code, 409)


if __name__ == "__main__":
    unittest.main()
