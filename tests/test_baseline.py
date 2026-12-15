import contextlib
import importlib.util
import io
import sqlite3
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from cratekeeper_cue_guess import baseline
from cratekeeper.testing import make_db

SR, BPM, START = 22050, 128.0, 0.3
BEAT = 60 / BPM


def bar(n: int) -> float:
    return START + 4 * n * BEAT


def synth(path: Path, bars: int = 64) -> None:
    """Kicks on every beat; bars 16-47 are louder with noise on top, so the changes are at 16 and 48."""
    rng = np.random.default_rng(0)
    x = np.zeros(int(SR * (bar(bars) + 1)), dtype=np.float32)
    t = np.arange(int(0.15 * SR)) / SR
    kick = (np.sin(2 * np.pi * 55 * t) * np.exp(-t * 30)).astype(np.float32)
    for b in range(bars * 4):
        i = int((START + b * BEAT) * SR)
        x[i:i + len(kick)] += kick * (0.9 if 64 <= b < 192 else 0.3)
    loud = slice(int(bar(16) * SR), int(bar(48) * SR))
    x[loud] += 0.1 * rng.standard_normal(loud.stop - loud.start).astype(np.float32)
    sf.write(path, np.stack([x, x], axis=1), SR)


class Matching(unittest.TestCase):
    def test_each_guess_and_cue_once(self):
        self.assertEqual(baseline.matched([10.0, 10.1], [10.05], 0.5), 1)
        self.assertEqual(baseline.matched([10.0, 20.0], [10.2, 20.6, 30.0], 0.5), 1)
        self.assertEqual(baseline.matched([], [1.0], 0.5), 0)


class Synthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.addClassCleanup(shutil.rmtree, cls.tmp, True)
        cls.wav = cls.tmp / "music" / "track.wav"
        cls.wav.parent.mkdir()
        synth(cls.wav)

    def test_finds_the_changes(self):
        total, bass, fps = baseline.envelopes(str(self.wav))
        g = baseline.guess(total, bass, fps, BPM)
        self.assertLess(abs(g["beats"][0] - START), 0.05)
        for want in (bar(16), bar(48)):
            self.assertLess(min(abs(t - want) for t in g["start + top 3"]), BEAT / 2)
        # the only rise is at bar 16, so that's a drop, with its build cue 8 bars before
        for want in (bar(8), bar(16)):
            self.assertLess(min(abs(t - want) for t in g["2 drops"]), BEAT / 2)

    def test_given_beats(self):
        """A beat tracker's beats (here the true ones) replace the fixed grid; the wrong BPM is then ignored."""
        total, bass, fps = baseline.envelopes(str(self.wav))
        g = baseline.guess(total, bass, fps, BPM / 2, START + BEAT * np.arange(64 * 4))
        self.assertEqual(len(g["beats"]), 64 * 4)
        for want in (bar(8), bar(16)):
            self.assertLess(min(abs(t - want) for t in g["2 drops"]), BEAT / 2)

    @unittest.skipUnless(importlib.util.find_spec("madmom"), "needs the dbn extra")
    def test_dbn_drops_a_stray_peak(self):
        """Model output with a beat every 0.5 s (50 frames/s) and one stray peak between two beats, as in a fill:
        minimal keeps it, the DBN keeps only the steady pulse."""
        beat = np.full(50 * 60, -10.0, dtype=np.float32)
        beat[25::25] = 10
        beat[25 * 40 + 12] = 10
        down = np.full_like(beat, -10.0)
        down[25::100] = 10
        self.assertEqual(len(baseline.frames_to_beats(beat, down, "minimal")[0]), len(beat[25::25]) + 1)
        dbn = baseline.frames_to_beats(beat, down, "dbn")[0]
        self.assertLess(np.abs(np.diff(dbn) - 0.5).max(), 0.03)

    def test_fit_grid(self):
        """Beats at 120 BPM with a stray, and a half-time stretch, as the DBN gives in a DnB breakdown:
        the fitted grid stays straight, and downbeats on every 4th beat from beat 2 give bar phase 2."""
        true = 0.2 + 0.5 * np.arange(402)
        beats = np.sort(np.concatenate([np.delete(true, np.arange(101, 160, 2)), [30.33]]))
        downs = true[2::4]
        grid, bar = baseline.fit_grid(beats, downs, 120, 200.5)
        np.testing.assert_allclose(grid, true[:len(grid)] + baseline.LAG, atol=0.002)
        self.assertEqual((len(grid), bar), (401, 2))
        # read at half Mixxx's tempo: a beat goes back between each; the bars stay put
        grid, bar = baseline.fit_grid(true[::2], downs, 120, 200.5)
        np.testing.assert_allclose(grid, true[:len(grid)] + baseline.LAG, atol=0.002)
        self.assertEqual(bar, 2)
        self.assertIsNone(baseline.fit_grid(true, np.zeros(0), 120, 200.5)[1])
        # DnB that Mixxx read at half (87): Beat This's 174 stays; other double-time reads go to Mixxx's tempo
        dnb = 0.1 + 60 / 174 * np.arange(1000)
        self.assertAlmostEqual(60 / np.median(np.diff(baseline.fit_grid(dnb, dnb[::4], 87, 340)[0])), 174, places=1)
        self.assertAlmostEqual(60 / np.median(np.diff(baseline.fit_grid(true, true[::4], 60, 200.5)[0])), 60, places=1)
        # a fitted tempo a hair off a whole BPM is that BPM, Mixxx's when it's whole and close (Riddims: 175.58 -> 175)
        self.assertEqual(baseline.whole_bpm(175.58, 175.0), 175)
        self.assertEqual(baseline.whole_bpm(174.69, 87.5), 175)  # Mixxx's half-tempo read, doubled
        self.assertEqual(baseline.whole_bpm(128.06, 127.4), 128)  # Mixxx not whole: the nearest whole
        self.assertIsNone(baseline.whole_bpm(104.51, 104.58))  # neither: kept as fitted
        drifted = 0.3 + 60 / 175.3 * np.arange(800)
        self.assertAlmostEqual(60 / np.median(np.diff(baseline.fit_grid(drifted, drifted[::4], 175, 280)[0])), 175, places=6)
        # a tempo that changes (or a file that skips) fits no straight grid: none, so Mixxx's stays
        ramp = np.cumsum(60 / np.linspace(120, 132, 500))
        self.assertEqual(baseline.fit_grid(ramp, ramp[::4], 126, ramp[-1] + 1), (None, None))
        # an intro at another tempo doesn't pull the grid off the tempo the rest runs at (Trumpets)
        song = np.round(np.concatenate([60 / 128 * np.arange(64), 30 + 60 / 135 * np.arange(540)]) * 50) / 50
        g, _ = baseline.fit_grid(song, song[::4], 133, song[-1] + 1)
        self.assertAlmostEqual(60 / np.median(np.diff(g)), 135, places=6)

    def test_bar_phase_limits_phrase_starts(self):
        total, bass, fps = baseline.envelopes(str(self.wav))
        beats = START + BEAT * np.arange(64 * 4)
        for bar in range(4):
            g = baseline.guess(total, bass, fps, BPM, beats, bar)
            self.assertEqual(round((g["phrase"][0] - START) / BEAT) % 4, bar)

    def test_drops_stay_apart(self):
        r = np.zeros(200)
        r[[100, 101, 140, 30]] = [5, 4.9, 4, 3]
        self.assertEqual(baseline.drops(r), [100, 30])

    def test_end_to_end_on_a_test_db(self):
        dbfile = self.tmp / "mixxxdb.sqlite"
        make_db(dbfile, [(str(self.wav), 4), (str(self.tmp / "music/unmarked.wav"), 2)], str(self.wav.parent))
        con = sqlite3.connect(dbfile)
        con.execute("UPDATE library SET bpm = ?, samplerate = ?, channels = 2 WHERE id = 1", (BPM, SR))
        for h, t in enumerate([START, bar(16), bar(32), bar(48)]):
            con.execute("UPDATE cues SET position = ? WHERE track_id = 1 AND hotcue = ?", (t * SR * 2, h))
        con.commit()
        con.close()
        cfg = mock.Mock(mixxx_db=self.tmp / "not-this.sqlite", state_dir=self.tmp / "state")
        for run in ("first", "resumed"):
            out = io.StringIO()
            with mock.patch.object(baseline.host, "load_config", return_value=cfg), contextlib.redirect_stdout(out):
                self.assertEqual(baseline.main(["--db", str(dbfile), "-j", "1"]), 0)
            text = out.getvalue()
            self.assertIn("1 marked tracks", text)
            self.assertIn("0 to analyze" if run == "resumed" else "1 to analyze", text)
            self.assertIn("within 0.1 beat of the beat grid: 100%", text)
            self.assertRegex(text, r"start \+ top 3\s+(75|100)%")
        # a line cut short by a crash is ignored, so that track just runs again
        saved = cfg.state_dir / "cue-guess" / "baseline-mixxx.jsonl"
        saved.write_text(saved.read_text() + '{"key": "cut sh')
        self.assertEqual(len(baseline.load_done(saved)), 1)

    def test_remap(self):
        """A database from another machine: its paths start elsewhere, so they're rewritten to where the files are here."""
        dbfile = self.tmp / "elsewhere.sqlite"
        make_db(dbfile, [("/other/machine/track.wav", 4)], "/other/machine")
        con = sqlite3.connect(dbfile)
        con.execute("UPDATE library SET bpm = ?, samplerate = ?, channels = 2 WHERE id = 1", (BPM, SR))
        con.commit()
        con.close()
        cfg = mock.Mock(mixxx_db=self.tmp / "not-this.sqlite", state_dir=self.tmp / "remap-state")
        out = io.StringIO()
        with mock.patch.object(baseline.host, "load_config", return_value=cfg), contextlib.redirect_stdout(out):
            self.assertEqual(baseline.main(["--db", str(dbfile), "-j", "1", "--remap", f"/other/machine={self.wav.parent}"]), 0)
        self.assertIn("Analyzed 1, skipped 0", out.getvalue())
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            baseline.main(["--db", str(dbfile), "--remap", "no-equals-sign"])

    def test_refuses_the_live_db(self):
        cfg = mock.Mock(mixxx_db=self.wav)
        with mock.patch.object(baseline.host, "load_config", return_value=cfg), self.assertRaises(SystemExit):
            baseline.main(["--db", str(self.wav)])


class TrueBpm(unittest.TestCase):
    def test_dnb_misreads_corrected_others_kept(self):
        self.assertEqual(baseline.true_bpm(87, "dnb, liquid funk"), 174)
        self.assertEqual(baseline.true_bpm(115, "dnb"), 172.5)
        self.assertEqual(baseline.true_bpm(174, "dnb"), 174)
        self.assertEqual(baseline.true_bpm(87, "hip hop"), 87)
        self.assertEqual(baseline.true_bpm(87, None), 87)


class UncuedGenre(unittest.TestCase):
    def test_blues_and_swing_but_not_new_jack_swing(self):
        for g in ("Blues", "Big Band / Swing", "jazz, swing big band, classic swing"):
            self.assertTrue(baseline.uncued_genre(g), g)
        for g in ("swing, 90s r&b, new jack swing", "house, soulful house, new jack swing", "dnb", None):
            self.assertFalse(baseline.uncued_genre(g), g)


if __name__ == "__main__":
    unittest.main()
