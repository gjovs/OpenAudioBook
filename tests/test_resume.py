import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import soundfile as sf

from app import jobs


class TestResumeCheckpoint(unittest.TestCase):
    def test_resume_keeps_profile_skips_done_and_translated(self):
        with tempfile.TemporaryDirectory() as td:
            jdir = Path(td) / "job1"
            (jdir / "segments").mkdir(parents=True)
            (jdir / "native24").mkdir(parents=True)
            sr24, sr44 = 24000, 44100
            sine24 = 0.05 * np.sin(np.arange(4800, dtype=np.float32) * 0.05)

            def write_wavs(i):
                sf.write(str(jdir / "native24" / f"seg_{i:04d}.wav"), sine24, sr24, subtype="PCM_16")
                sf.write(str(jdir / "segments" / f"seg_{i:04d}.wav"), np.repeat(sine24, 2)[:8820], sr44, subtype="PCM_16")

            write_wavs(0)  # seg 0 really done

            segs = []
            for i in range(4):
                done = i in (0, 3)  # seg 3 claims done but files missing
                segs.append({
                    "index": i, "page": 1, "unit_label": "seção", "chapter": "C",
                    "is_heading": False, "para_break_before": True,
                    "orig_text": f"Original text number {i}",
                    "text_ptbr": "" if (i == 2 or i == 3) else f"Texto já traduzido {i}.",
                    "needs_translation": i in (1, 2),
                    "status": "done" if done else "cancelled",
                    "audio_url": f"/api/jobs/job1/segments/{i}.wav" if done else None,
                    "audio_s": 0.2 if done else None, "gen_s": 0.05 if done else None,
                })
            segs[3]["needs_translation"] = False
            segs[3]["text_ptbr"] = "Texto três já traduzido."

            job = {
                "id": "job1", "filename": "book.epub", "format": "epub", "status": "cancelled",
                "stage": "cancelled", "stage_label": "Cancelado", "engine": "omnivoice",
                "voice": "sofia", "lang_mode": "auto", "profile_id": "clara_livros",
                "profile_kind": "clone", "num_steps": 32, "speech_speed": 1.18,
                "prosody_mode": "subtle", "use_sr": False, "sample_rate": 44100,
                "keep_warm": False, "cancel_requested": True, "segments": segs,
                "pages": {"from": 3, "to": 3, "total_units": 15, "unit_label": "seção"},
                "created_at": jobs._now(), "created_ts": 1.0, "synth_wall_s": 0.05, "translation_s": 1.0,
            }
            jdir.mkdir(parents=True, exist_ok=True)
            (jdir / "manifest.json").write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")

            old_hash = (jdir / "segments" / "seg_0000.wav").read_bytes()

            fake_fluid = MagicMock()
            calls_tts = []

            def fake_synth(text, out_wav, **kw):
                calls_tts.append((text, kw))
                wav = 0.05 * np.sin(np.linspace(0, 10, 4800, dtype=np.float32))
                Path(out_wav).parent.mkdir(parents=True, exist_ok=True)
                sf.write(str(out_wav), wav, 24000, subtype="PCM_16")
                return 0.02, 0.2, 24000

            fake_fluid.synthesize_omnivoice.side_effect = fake_synth
            fake_nmt = MagicMock()
            fake_nmt.translate.return_value = "Texto do número dois traduzido agora."

            with patch.object(jobs.config, "JOBS_DIR", Path(td)), \
                 patch.object(jobs, "_jobs", {}), \
                 patch.object(jobs, "_active_job_ids", set()), \
                 patch.object(jobs, "_ensure_worker"), \
                 patch.object(jobs._queue, "put"), \
                 patch.object(jobs, "nmt_runtime", fake_nmt), \
                 patch.object(jobs, "fluid_runtime", fake_fluid):
                resumed = jobs.resume_job("job1")
                # Verify same profile/config preserved before running
                self.assertEqual(resumed["profile_id"], "clara_livros")
                self.assertEqual(resumed["num_steps"], 32)
                self.assertEqual(resumed["speech_speed"], 1.18)
                self.assertEqual(resumed["segments"][0]["status"], "done")
                self.assertNotEqual(resumed["segments"][3]["status"], "done")  # missing files demoted

                resumed["status"] = "running"
                jobs._synthesize_with_omnivoice(resumed)

            # NMT translated ONLY seg 2 (seg 1 already had text_ptbr)
            self.assertEqual(fake_nmt.translate.call_count, 2)  # 1 warmup + 1 real
            real_tr_texts = [c.args[0] for c in fake_nmt.translate.call_args_list]
            self.assertIn("Original text number 2", real_tr_texts)
            self.assertEqual(len(real_tr_texts), 2)

            # TTS ran for seg 1, seg 3 and warmup ("Olá.") -> seg 0 preserved untouched
            synth_texts = [t for t, _ in calls_tts]
            self.assertIn("Texto já traduzido 1.", synth_texts)
            self.assertIn("Texto três já traduzido.", synth_texts)
            self.assertIn("Texto do número dois traduzido agora.", synth_texts)
            self.assertNotIn("Texto já traduzido 0.", synth_texts)
            self.assertEqual((Path(td) / "job1" / "segments" / "seg_0000.wav").read_bytes(), old_hash)

            self.assertTrue(all(s["status"] == "done" for s in resumed["segments"]))


if __name__ == "__main__":
    unittest.main()
