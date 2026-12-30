import random
import unittest

import numpy as np

from app.prosody import (
    PAUSE_RANGES_MS,
    assemble_phrases,
    boundary_kind,
    plan_boundary,
    split_into_phrases,
    synthesize_soft_breath,
)
from app.voice_profiles import list_profiles, public_profile


class TestPhraseSplitting(unittest.TestCase):
    def test_sentences_kept_whole(self):
        text = "A noite caiu sobre a cidade. As luzes acenderam devagar. Todos foram para casa."
        parts = split_into_phrases(text)
        self.assertEqual(len(parts), 3)
        self.assertTrue(parts[0].endswith("."))

    def test_long_sentence_splits_at_commas(self):
        text = (
            "Quando o sol começou a se pôr atrás das montanhas distantes, as nuvens ficaram douradas e os pássaros voltaram rapidamente para os ninhos, "
            "enquanto as pessoas que estavam na praça central paravam para admirar a paisagem antes de seguir caminho para jantar com suas famílias."
        )
        parts = split_into_phrases(text, max_words=25)
        self.assertGreaterEqual(len(parts), 2)
        for p in parts:
            self.assertLessEqual(len(p.split()), 35)
        joined = " ".join(parts)
        self.assertEqual(joined.split(), text.split())

    def test_boundary_kind_classification(self):
        self.assertEqual(boundary_kind("Olá, tudo bem?"), "question")
        self.assertEqual(boundary_kind("Que legal!"), "exclaim")
        self.assertEqual(boundary_kind("Espere…"), "ellipsis")
        self.assertEqual(boundary_kind("Por exemplo,"), "comma")
        self.assertEqual(boundary_kind("Fim da frase."), "sentence")


class TestSubtleProsody(unittest.TestCase):
    def test_pauses_stay_in_bounded_ranges(self):
        rng = random.Random(42)
        for mode in ("subtle", "moderado"):
            for kind, (lo, hi) in PAUSE_RANGES_MS[mode].items():
                for _ in range(30):
                    pause, breath = plan_boundary(kind, mode, rng)
                    self.assertGreaterEqual(pause, int(lo * 0.85))
                    self.assertLessEqual(pause, int(hi * 1.2) + 20)
                    if pause < 300:
                        self.assertFalse(breath)
                    if kind == "comma":
                        self.assertFalse(breath)

    def test_breath_volume_is_quiet_and_capped(self):
        rng = np.random.default_rng(1)
        breath = synthesize_soft_breath(24000, 200, speech_rms=0.15, mode="subtle", rng=rng)
        self.assertLessEqual(float(np.max(np.abs(breath))), 0.045)
        self.assertGreater(float(np.max(np.abs(breath))), 0.001)

    def test_assemble_deterministic_and_counts_breaths(self):
        sr = 24000
        rng = np.random.default_rng(7)
        wavs = [np.full(sr, 0.05, dtype=np.float32) for _ in range(5)]
        texts = ["Primeira frase.", "Segunda frase.", "Terceira frase?", "Quarta frase.", "Fim."]
        a1, b1 = assemble_phrases(wavs, texts, sr, "subtle", seed=99)
        a2, b2 = assemble_phrases(wavs, texts, sr, "subtle", seed=99)
        self.assertEqual(b1, b2)
        np.testing.assert_array_equal(a1, a2)
        a_off, b_off = assemble_phrases(wavs, texts, sr, "off", seed=99)
        self.assertEqual(b_off, 0)
        self.assertGreaterEqual(len(a1), 5 * sr)


class TestBuiltinProfiles(unittest.TestCase):
    def test_builtin_profiles_cover_three_kinds(self):
        kinds = {p["kind"] for p in list_profiles()}
        self.assertTrue({"clone", "design", "auto"}.issubset(kinds))
        for p in list_profiles():
            pub = public_profile(p)
            self.assertIn("id", pub)
            if pub["kind"] == "clone":
                self.assertTrue(pub["ref_text"], f"Clone profile missing transcript: {pub['id']}")


if __name__ == "__main__":
    unittest.main()
