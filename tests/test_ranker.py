import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cratekeeper_cue_guess import baseline, ranker
from test_baseline import BEAT, BPM, bar, synth


class Labels(unittest.TestCase):
    def test_drops_are_cues_with_a_cue_8_bars_before(self):
        cues = [10.0, 10 + 32 * BEAT, 100.0, 100 + 32 * BEAT]
        self.assertEqual(ranker.drop_cues(cues, BEAT), [cues[1], cues[3]])
        self.assertEqual(ranker.drop_cues([1.0, 50.0], BEAT), [1.0, 50.0])  # no pattern: all cues


class PhrasePhase(unittest.TestCase):
    def test_phrases_start_where_the_sections_change(self):
        """Sections of 32 beats from beat 12, each a different sound, with a rise into each: phase 12;
        told bars start on beat 1 (not 12 mod 4 = 0), the best bar start nearest it, 13 or 9."""
        rng = np.random.default_rng(0)
        n, start = 320, 12
        section = (np.arange(n) - start) // 32
        mel = rng.normal(size=(12, 40))[section % 12] + 0.1 * rng.normal(size=(n, 40))
        short = np.where((np.arange(n) - start) % 32 == 0, 3.0, 0.0) + 0.1 * rng.normal(size=n)
        ch = np.abs(short)
        self.assertEqual(ranker.phrase_phase(ch, short, mel, None), start)
        self.assertEqual(ranker.phrase_phase(ch, short, mel, 0), start)
        self.assertIn(ranker.phrase_phase(ch, short, mel, 1), (9, 13))


class Layout(unittest.TestCase):
    def track(self, genre):
        n = 400
        rng = np.random.default_rng(0)
        return {"beats": np.arange(n) * BEAT, "idx": np.array([80, 100, 160, 240, 320]), "beat": BEAT, "genre": genre,
                "lay": rng.normal(size=(n, 4))}

    def test_four_drops_and_the_template(self):
        t = self.track("house")
        s = np.array([0.9, 0.8, 0.7, 0.6, 0.5])  # beat 100 is within 16 bars of 80: never both
        self.assertEqual(ranker.pick(t, s), sorted(t["beats"][[80, 80 - 32, 160, 160 - 32]].tolist()))
        self.assertEqual(ranker.pick(t, s, four=True), t["beats"][[80, 160, 240, 320]].tolist())

    def test_classifier_learns_when_4_drops_win(self):
        s = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
        row = ranker.layout_row(self.track("dnb"), s)
        self.assertEqual(row.shape, (len(ranker.LAYOUT_FEATURES),))
        self.assertIsNone(ranker.fit_layout(np.vstack([row] * 4), np.zeros(4), np.ones(4)))  # nothing to learn
        rows = np.vstack([ranker.layout_row(self.track(g), s) for g in ("dnb", "house")] * 30)  # 20+ rows a leaf
        model = ranker.fit_layout(rows, np.tile([1.0, 0.0], 30), np.ones(60))
        self.assertTrue(ranker.four_drops(model, self.track("dnb"), s))
        self.assertFalse(ranker.four_drops(model, self.track("house"), s))
        self.assertFalse(ranker.four_drops(None, self.track("dnb"), s))


class Folds(unittest.TestCase):
    def test_artists_together_genres_spread(self):
        self.assertEqual(ranker.artist_key("Sub Focus feat. Kele"), "sub focus")
        self.assertEqual(ranker.artist_key("Wilkinson & Sub Focus"), "wilkinson")
        self.assertEqual(ranker.artist_key("Lynx"), "lynx")  # an "x" inside a name isn't a split
        tracks = [{"artist": f"artist {i % 40}", "genre": ("dnb, neuro" if i % 4 else "eurodance")} for i in range(200)]
        fold = ranker.folds(tracks, seed=0)
        for a in {t["artist"] for t in tracks}:
            self.assertEqual(len({f for t, f in zip(tracks, fold) if t["artist"] == a}), 1)
        euro = [f for t, f in zip(tracks, fold) if t["genre"] == "eurodance"]
        self.assertEqual(sorted(np.bincount(euro, minlength=ranker.FOLDS)), [10] * ranker.FOLDS)


class OnSynthetic(unittest.TestCase):
    def test_candidate_at_the_rise_and_ranker_learns_it(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        wav = tmp / "track.wav"
        synth(wav)
        total, bass, fps = baseline.envelopes(str(wav))
        beats, idx, X = ranker.candidates(total, bass, fps, BPM, *ranker.spectra(str(wav)))
        self.assertEqual(X.shape, (len(idx), len(ranker.FEATURES)))
        times = beats[idx] / fps
        y = (np.abs(times - bar(16)) <= BEAT).astype(float)
        self.assertEqual(y.sum(), 1)
        model = ranker.fit(np.vstack([X] * 4), np.concatenate([y] * 4))
        t = {"beats": beats / fps, "idx": idx}
        g = ranker.pick(t, ranker.score(model, X))
        self.assertTrue(any(abs(x - bar(16)) <= BEAT for x in g))
        self.assertTrue(any(abs(x - bar(8)) <= BEAT for x in g))


if __name__ == "__main__":
    unittest.main()
