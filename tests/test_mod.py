import contextlib
import io
import json
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from cratekeeper_cue_guess import APPROVED_COLOR, GUESS_COLOR, GUESS_LABEL, NEW_MIX_REVIEW, REVIEW_CRATE, CueGuess, guess, markers, training, writable
from cratekeeper import db, mods
from cratekeeper.testing import make_db
from test_baseline import BPM, SR, bar, synth

RATE, CH = 48000, 2


class Mod(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.db = self.tmp / "mixxxdb.sqlite"
        self.paths = [str(self.tmp / f"{n}.mp3") for n in "abc"]
        make_db(self.db, [(self.paths[0], 4), (self.paths[1], 0), (self.paths[2], 0)], str(self.tmp))
        con = sqlite3.connect(self.db)
        con.execute("UPDATE library SET samplerate = ?, channels = ?", (RATE, CH))
        con.commit()
        con.close()
        self.state = self.tmp / "state"
        self.write_guesses({2: [10.0, 20.0, 60.0, 70.0], 1: [1.0, 2.0, 3.0, 4.0],
                            3: [5.0, 6.0, 7.0, 8.0]}, paths={3: "/elsewhere/c.mp3"})
        patcher = mock.patch.object(db, "mixxx_running", return_value=False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def write_guesses(self, by_id, paths=None):
        self.state.mkdir(exist_ok=True)
        data = {str(t): {"path": (paths or {}).get(t, self.paths[t - 1]), "seconds": s} for t, s in by_id.items()}
        (self.state / "guesses.json").write_text(json.dumps(data))

    def run_mod(self, dry_run=False):
        return mods.run(self.db, [CueGuess(self.state)], self.tmp / "bk", self.tmp / "actions.log",
                        dry_run=dry_run, when="before")

    def run_both(self):
        """The mod: since 0.6.0 it moves cues and writes grids itself (Cratekeeper's crate_tracks)."""
        return self.run_mod()

    def test_the_mod_does_not_claim_tracks(self):
        self.assertFalse(CueGuess.owns.tracks)  # cratesync holds it: one mod at most
        self.assertTrue(CueGuess.owns.crate_tracks)  # its own crate's tracks only, beside cratesync

    def cues(self, tid):
        con = db.connect(self.db)
        return [tuple(r) for r in con.execute("SELECT hotcue, type, position, length, color, label FROM cues "
                                              "WHERE track_id = ? AND hotcue >= 0 ORDER BY hotcue", (tid,))]

    def test_writes_guesses_only_onto_tracks_without_cues_at_the_same_path(self):
        done, warnings = self.run_mod()
        self.assertEqual(warnings, [])
        s = RATE * CH
        self.assertEqual(self.cues(2), [(h, 1, p * s, 0, GUESS_COLOR, GUESS_LABEL) for h, p in enumerate([10, 20, 60, 70])])
        self.assertEqual(len(self.cues(1)), 4)  # had cues: untouched
        self.assertEqual(self.cues(3), [])  # the row points at another file now
        self.assertEqual(list(db.crate_members(db.connect(self.db), REVIEW_CRATE)), [2])
        self.assertEqual(json.loads((self.state / "written.json").read_text()), [2])

    def test_mono_and_stem_files_get_cues_at_the_same_place_as_stereo(self):
        for channels in (1, 8):  # Mixxx counts 2 samples per frame whatever the file has
            con = sqlite3.connect(self.db)
            con.execute("UPDATE library SET channels = ?", (channels,))
            con.commit()
            con.close()
            guesses = json.loads((self.state / "guesses.json").read_text())
            (_, cues), = writable(db.connect(self.db), guesses, set())
            self.assertEqual([pos for pos, _, _ in cues], [t * RATE * 2 for t in (10, 20, 60, 70)])

    def test_approval_recolors_and_a_cleared_track_is_not_guessed_again(self):
        self.run_mod()
        self.run_mod()  # still in the crate: nothing changes
        self.assertEqual({c[4] for c in self.cues(2)}, {GUESS_COLOR})
        con = db.connect(self.db, write=True)
        db.remove_from_crate(con, REVIEW_CRATE, 2)  # you approve it in Mixxx
        con.commit()
        self.run_mod()
        self.assertEqual({(c[4], c[5]) for c in self.cues(2)}, {(APPROVED_COLOR, "")})
        con = db.connect(self.db, write=True)
        con.execute("DELETE FROM cues WHERE track_id = 2")  # you clear it instead
        con.commit()
        self.run_mod()
        self.assertEqual(self.cues(2), [])

    def test_every_cues_and_cue_timing_crate_is_a_review_crate(self):
        timing = "Cue timing: new method"
        con = db.connect(self.db, write=True)
        db.add_to_crate(con, timing, 1)  # your cues: never training data while it's here
        db.add_to_crate(con, "Cues: 4 separate drops (examples)", 1)
        con.commit()
        self.assertEqual(guess.b.marked_tracks(db.connect(self.db)), [])
        g = json.loads((self.state / "guesses.json").read_text())
        g["2"]["crate"] = timing  # guess --crate on a review crate: the track stays in it
        (self.state / "guesses.json").write_text(json.dumps(g))
        con = db.connect(self.db, write=True)
        db.add_to_crate(con, timing, 2)
        con.commit()
        self.run_mod()
        self.run_mod()  # in the timing crate, not Cues: review: still unapproved
        con = db.connect(self.db)
        self.assertEqual((sorted(db.crate_members(con, timing)), list(db.crate_members(con, REVIEW_CRATE))), ([1, 2], []))
        self.assertEqual({c[4] for c in self.cues(2)}, {GUESS_COLOR})
        self.assertEqual(CueGuess().performance_hide(con)[0], {timing, "Cues: 4 separate drops (examples)"})
        con = db.connect(self.db, write=True)
        db.remove_from_crate(con, timing, 2)  # taking it out of the timing crate approves it
        con.commit()
        self.run_mod()
        self.assertEqual({(c[4], c[5]) for c in self.cues(2)}, {(APPROVED_COLOR, "")})
        self.assertEqual(guess.targets(db.connect(self.db), set(), timing), [])  # crate tracks with cues: not guessed

    def test_a_new_mix_is_guessed_again_and_reviewed_in_its_own_crate(self):
        self.run_mod()  # track 2 written and approved, as any other
        con = db.connect(self.db, write=True)
        db.remove_from_crate(con, REVIEW_CRATE, 2)
        con.execute("DELETE FROM cues WHERE track_id = 2 AND hotcue >= 0")  # its file is another mix now: cues cleared
        db.add_to_crate(con, "_extended", 2)
        con.commit()
        self.run_mod()
        self.assertEqual(self.cues(2), [])  # written before: a plain guess isn't written again
        con = sqlite3.connect(self.db)
        con.execute("UPDATE library SET bpm = 174")
        con.commit()
        con = db.connect(self.db)
        self.assertEqual([t["id"] for t in guess.targets(con, {2})], [3])
        self.assertEqual([(t["id"], t["new_mix"]) for t in guess.targets(con, {2}, "_extended")], [(2, True)])
        self.write_guesses({2: [11.0, 21.0, 61.0, 71.0], 3: [12.0, 22.0, 62.0, 72.0]})
        data = json.loads((self.state / "guesses.json").read_text())
        data["2"]["new_mix"] = data["3"]["new_mix"] = True  # two: each one's flag is cleared, not just the first
        (self.state / "guesses.json").write_text(json.dumps(data))
        done, warnings = self.run_mod()
        self.assertEqual(warnings, [])
        self.assertEqual(len(self.cues(2)), 4)
        con = db.connect(self.db)
        self.assertEqual((sorted(db.crate_members(con, NEW_MIX_REVIEW)), list(db.crate_members(con, REVIEW_CRATE))), ([2, 3], []))
        after = json.loads((self.state / "guesses.json").read_text())
        self.assertEqual([t for t in ("2", "3") if "new_mix" in after[t]], [])  # written once only
        con = db.connect(self.db, write=True)
        db.remove_from_crate(con, NEW_MIX_REVIEW, 2)  # approved
        con.commit()
        self.run_mod()
        self.assertEqual({(c[4], c[5]) for c in self.cues(2)}, {(APPROVED_COLOR, "")})

    def test_status_counts_each_stage(self):
        from cratekeeper_cue_guess import status
        con = db.connect(self.db)
        st = status(con, self.state)
        self.assertEqual((st["waiting"], st["in review"], st["done (left the crate)"]), (1, 0, 0))  # track 2 only
        self.run_mod()
        st = status(db.connect(self.db), self.state)
        self.assertEqual((st["waiting"], st["in review"], st["review list"][0][0]), (0, 1, 2))
        self.assertEqual(st["marked"], 1)  # track 1; track 2's guessed cues don't count
        con = db.connect(self.db, write=True)
        db.remove_from_crate(con, REVIEW_CRATE, 2)
        con.commit()
        st = status(db.connect(self.db), self.state)
        self.assertEqual((st["in review"], st["approved, not recolored yet"], st["done (left the crate)"]), (0, 1, 1))
        self.assertEqual(st["need analysis in Mixxx first"], 1)  # track 3: no cues, no BPM in the test db

    def test_review_name(self):
        from cratekeeper_cue_guess import review_name
        self.assertEqual([review_name(n) for n in (" mine ", "Cues: x", "Cue timing: y")],
                         ["Cues: mine", "Cues: x", "Cue timing: y"])

    def test_picked_tracks_wherever_they_stand_and_into_their_own_crate(self):
        for p in self.paths:
            Path(p).touch()
        con = sqlite3.connect(self.db)
        con.execute("UPDATE library SET bpm = 120")
        con.commit()
        g = lambda: json.loads((self.state / "guesses.json").read_text())
        con = db.connect(self.db)
        self.assertEqual(guess.track_states(con, g(), set()), {1: "yours", 2: "guessed", 3: "guessed"})
        self.run_mod()  # track 2 written, in Cues: review, untouched
        con = db.connect(self.db)
        self.assertEqual(guess.track_states(con, g(), {2})[2], "review")
        picked = {t["id"]: t for t in guess.chosen(con, ["2", self.paths[0], "3", "1"], g(), {2}, "Cues: mine")}
        self.assertEqual(list(picked), [2, 1, 3])  # once each
        self.assertEqual(picked[2]["replaces"]["seconds"], [10.0, 20.0, 60.0, 70.0])  # moved where it is
        self.assertNotIn("crate", picked[2])
        self.assertEqual((picked[1]["crate"], picked[1].get("waits")), ("Cues: mine", True))
        self.assertEqual((picked[3]["crate"], "new_mix" in picked[3]), ("Cues: mine", False))
        with self.assertRaises(SystemExit):
            guess.chosen(con, ["/nowhere.mp3"], g(), {2})
        sqlite3.connect(self.db).execute("UPDATE library SET bpm = 0 WHERE id = 3").connection.commit()
        with self.assertRaises(SystemExit):
            guess.chosen(db.connect(self.db), ["3"], g(), {2})

        data = g()  # track 1 guessed for a new crate: it waits while your cues are there
        data["1"].update(seconds=[30.0, 40.0, 80.0, 90.0], crate="Cues: mine")
        (self.state / "guesses.json").write_text(json.dumps(data))
        self.run_mod()
        self.assertEqual((len(self.cues(1)), GUESS_COLOR in {c[4] for c in self.cues(1)}), (4, False))  # yours, untouched
        con = db.connect(self.db, write=True)
        con.execute("DELETE FROM cues WHERE track_id = 1 AND hotcue >= 0")  # you clear them
        con.commit()
        self.run_mod()
        con = db.connect(self.db)
        self.assertEqual(({c[4] for c in self.cues(1)}, list(db.crate_members(con, "Cues: mine"))), ({GUESS_COLOR}, [1]))
        self.assertEqual(sorted(db.crate_members(con, REVIEW_CRATE)), [2])
        con = db.connect(self.db, write=True)
        db.remove_from_crate(con, "Cues: mine", 1)  # approved like any review crate
        db.remove_from_crate(con, REVIEW_CRATE, 2)
        con.execute("DELETE FROM cues WHERE track_id = 2 AND hotcue >= 0")  # and 2's cleared after approval
        con.commit()
        self.run_mod()
        self.assertEqual({c[4] for c in self.cues(1)}, {APPROVED_COLOR})
        again = guess.chosen(db.connect(self.db), ["2"], g(), {1, 2})[0]
        self.assertEqual((again["crate"], again["new_mix"]), (REVIEW_CRATE, True))  # written before: written again

    def test_review_crate_hidden_in_performance_mode_still_counts(self):
        from cratekeeper_cue_guess import status
        self.run_mod()
        con = db.connect(self.db, write=True)
        db.add_to_crate(con, NEW_MIX_REVIEW, 3)
        con.commit()
        self.assertEqual(CueGuess().performance_hide(con), ({REVIEW_CRATE, NEW_MIX_REVIEW}, set()))
        db.remove_from_crate(con, NEW_MIX_REVIEW, 3)
        con = db.connect(self.db, write=True)
        db.remove_from_crate(con, REVIEW_CRATE, 2)  # as if Cratekeeper parked the crate
        con.commit()
        st = status(con, self.state, [{"name": REVIEW_CRATE, "tracks": [2]}])
        self.assertEqual((st["in review"], st["approved, not recolored yet"], st["review hidden"]), (1, 0, True))

    def markers(self, tid):
        q = "SELECT type, position, length FROM cues WHERE track_id = ? AND type IN (6, 7) ORDER BY type"
        return [tuple(r) for r in db.connect(self.db).execute(q, (tid,))]

    def test_intro_and_outro_only_where_unset_and_only_in_review(self):
        s, end = RATE * CH, 100.0 * RATE * CH
        con = sqlite3.connect(self.db)
        for tid, intro_len, outro_pos in ((1, 700, 50 * s), (2, 0, -1)):  # track 1: yours; track 2: unset
            con.execute("INSERT INTO cues (track_id, type, position, length, hotcue) VALUES (?, 6, 1000, ?, -1)", (tid, intro_len))
            con.execute("INSERT INTO cues (track_id, type, position, length, hotcue) VALUES (?, 7, ?, ?, -1)",
                        (tid, outro_pos, end if outro_pos == -1 else end - outro_pos))
        con.commit()
        con.close()
        data = json.loads((self.state / "guesses.json").read_text())
        for t in ("1", "2"):
            data[t].update({"intro": 5.0, "outro": 80.0})
        (self.state / "guesses.json").write_text(json.dumps(data))
        mine = self.markers(1)
        done, warnings = self.run_mod()
        self.assertEqual(warnings, [])
        self.assertEqual(self.markers(2), [(6, 1000, 5 * s - 1000), (7, 80 * s, end - 80 * s)])
        self.assertEqual(self.markers(1), mine)  # yours: untouched

        con = sqlite3.connect(self.db)  # a track you approved before its markers were guessed: left alone
        con.execute("UPDATE cues SET length = 0 WHERE track_id = 2 AND type = 6")
        con.commit()
        con.close()
        c = db.connect(self.db, write=True)
        db.remove_from_crate(c, REVIEW_CRATE, 2)
        c.commit()
        self.run_mod()
        self.assertEqual(self.markers(2)[0], (6, 1000, 0))

    def test_unapproved_guesses_are_not_training_data(self):
        from cratekeeper_cue_guess import baseline
        self.run_mod()  # track 2 gets 4 guessed cues
        self.assertEqual([t["id"] for t in baseline.marked_tracks(db.connect(self.db))], [1])
        c = db.connect(self.db, write=True)
        db.remove_from_crate(c, REVIEW_CRATE, 2)
        c.commit()
        self.run_mod()  # approved: labels cleared, so it's yours now
        self.assertEqual([t["id"] for t in baseline.marked_tracks(db.connect(self.db))], [1, 2])

    def test_djay_cues_are_not_training_data(self):
        from cratekeeper_cue_guess import baseline
        con = db.connect(self.db, write=True)
        con.execute("UPDATE cues SET label = 'djay' WHERE id = (SELECT MIN(id) FROM cues WHERE track_id = 1 AND hotcue >= 0)")
        con.commit()
        self.assertEqual(baseline.marked_tracks(db.connect(self.db)), [])

    def guess_entry(self, tid, **extra):
        data = json.loads((self.state / "guesses.json").read_text())
        data[str(tid)].update(extra)
        (self.state / "guesses.json").write_text(json.dumps(data))

    def test_re_guess_moves_untouched_cues_only(self):
        s = RATE * CH
        self.run_both()  # track 2: guessed cues at 10, 20, 60, 70 s, in review
        old = {"seconds": [10.0, 20.0, 60.0, 70.0]}
        self.guess_entry(2, seconds=[12.0, 22.0, 62.0, 72.0], replaces=old)
        done, warnings = self.run_both()
        self.assertEqual(warnings, [])
        self.assertEqual(self.cues(2), [(h, 1, p * s, 0, GUESS_COLOR, GUESS_LABEL) for h, p in enumerate([12, 22, 62, 72])])
        self.run_both()  # the cues aren't at the old guess any more: nothing moves twice
        self.assertEqual([c[2] for c in self.cues(2)], [p * s for p in (12, 22, 62, 72)])

        con = db.connect(self.db, write=True)  # you move one cue: the track is yours, left as it is
        con.execute("UPDATE cues SET position = ? WHERE track_id = 2 AND hotcue = 0", (13 * s,))
        con.commit()
        self.guess_entry(2, seconds=[14.0, 24.0, 64.0, 74.0], replaces={"seconds": [12.0, 22.0, 62.0, 72.0]})
        self.run_both()
        self.assertEqual([c[2] for c in self.cues(2)], [p * s for p in (13, 22, 62, 72)])

    def test_grid_only_over_an_unlocked_mixxx_grid(self):
        import struct
        blob = lambda bpm, first: (b"\x0a\x09\x09" + struct.pack("<d", bpm)  # noqa: E731
                                   + b"\x12" + bytes([len(db._enc_varint(first)) + 1]) + b"\x08" + db._enc_varint(first))
        con = sqlite3.connect(self.db)
        con.execute("UPDATE library SET beats_version = 'BeatGrid-2.0', beats_sub_version = 'rounding=V4', bpm = 87, "
                    "bpm_lock = 1, beats = ? WHERE id = 2", (blob(87.0, 1000),))
        con.commit()
        con.close()
        self.guess_entry(2, grid={"bpm": 174.0, "first": 0.5}, was={"bpm": 87.0, "first": 1000})
        self.run_both()  # locked: yours
        row = lambda: db.connect(self.db).execute("SELECT bpm, bpm_lock, beats, beats_version FROM library WHERE id = 2").fetchone()  # noqa: E731
        self.assertEqual(row()[0], 87)
        self.assertFalse((self.state / "gridded.json").exists() and json.loads((self.state / "gridded.json").read_text()))

        con = sqlite3.connect(self.db)  # unlocked, but you doubled it since the guess: still yours
        con.execute("UPDATE library SET bpm_lock = 0, bpm = 174, beats = ? WHERE id = 2", (blob(174.0, 1000),))
        con.commit()
        self.run_both()
        self.assertEqual(row()[0], 174)
        self.assertEqual(db.beat_frames(row()[2], row()[3]), [1000])

        con.execute("UPDATE library SET bpm = 87, beats = ? WHERE id = 2", (blob(87.0, 1000),))  # as the guess saw it
        con.commit()
        con.close()
        done, warnings = self.run_both()  # track 2 is in review now: its Mixxx grid is replaced and locked
        self.assertEqual(warnings, [])
        bpm, lock, beats, version = row()
        self.assertEqual((bpm, lock, db.beat_frames(beats, version)), (174.0, 1, [round(0.5 * RATE)]))
        self.assertEqual(json.loads((self.state / "gridded.json").read_text()), {"2": {"bpm": 174.0, "first": round(0.5 * RATE)}})

        # a better guess later (whole BPM): the mod leaves its own locked grid; a session with `tracks` refreshes it
        self.guess_entry(2, grid={"bpm": 175.0, "first": 0.5}, was={"bpm": 174.0, "first": round(0.5 * RATE)})
        self.run_mod()
        self.assertEqual(row()[0], 174)
        from cratekeeper_cue_guess import apply_review
        state = self.state

        class Refresh:
            name, version, owns = "cs", "0", mods.Owns(tracks=True)

            def session(self, ctx):
                apply_review(ctx, state, own_locked=True)
        mods.run(self.db, [Refresh()], self.tmp / "bk", self.tmp / "actions.log", dry_run=False, when="before")
        self.assertEqual((row()[0], row()[1]), (175.0, 1))

    def test_grids_fitted_again_only_where_still_ours_or_unchanged(self):
        import struct
        blob = (b"\x0a\x09\x09" + struct.pack("<d", 87.0) + b"\x12" + bytes([len(db._enc_varint(1000)) + 1]) + b"\x08"
                + db._enc_varint(1000))
        self.run_mod()  # track 2 gets its guess and joins review
        con = sqlite3.connect(self.db)
        con.execute("UPDATE library SET beats_version = 'BeatGrid-2.0', beats_sub_version = 'rounding=V4', bpm = 87, "
                    "beats = ?, duration = 200 WHERE id = 2", (blob,))
        con.commit()
        con.close()
        g, now = json.loads((self.state / "guesses.json").read_text()), {"bpm": 87.0, "first": 1000}
        pick = lambda gridded, skip=(), **e: [t["id"] for t in guess.grids_in_review(  # noqa: E731
            db.connect(self.db), {**g, "2": {**g["2"], **e}}, gridded, set(skip))]
        self.assertEqual(pick({}, was=now), [2])  # Mixxx's grid, as the guess saw it
        self.assertEqual(pick({}, was={"bpm": 87.0, "first": 999}), [])  # changed since the guess: yours
        self.assertEqual(pick({2: now}), [2])  # the grid the mod wrote, unchanged
        self.assertEqual(pick({2: {"bpm": 86.0, "first": 1000}}), [])  # changed since the mod wrote it: yours
        self.assertEqual(pick({2: now}, skip=[2]), [])  # guessed again in full instead

    def test_dry_run_writes_nothing(self):
        before = self.db.read_bytes()
        done, warnings = self.run_mod(dry_run=True)
        self.assertEqual(warnings, [])
        self.assertTrue(any("add 4 hot cues" in line for line in done["cue-guess"]))
        self.assertEqual(self.db.read_bytes(), before)
        self.assertFalse((self.state / "written.json").exists())


class GuessCommand(unittest.TestCase):
    def setUp(self):
        self.tmp = tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        (tmp / "music").mkdir()
        wavs = [tmp / "music" / f"{n}.wav" for n in range(4)]
        synth(wavs[0])
        for w in wavs[1:]:
            shutil.copy(wavs[0], w)
        dbfile = tmp / "mixxxdb.sqlite"
        make_db(dbfile, [(str(w), 4 if i < 3 else 0) for i, w in enumerate(wavs)], str(tmp / "music"))
        con = sqlite3.connect(dbfile)
        con.execute("UPDATE library SET bpm = ?, samplerate = ?, channels = 2", (BPM, SR))
        for h, t in enumerate([bar(8), bar(16), bar(32), bar(40)]):  # the synth's one rise is at bar 16
            con.execute("UPDATE cues SET position = ? WHERE track_id < 4 AND hotcue = ?", (t * SR * 2, h))
        for tid in (1, 2, 3):  # your intro ends on your first cue; your outro starts 8 bars after your last
            con.execute("INSERT INTO cues (track_id, type, position, length, hotcue) VALUES (?, 6, 0, ?, -1)", (tid, bar(8) * SR * 2))
            con.execute("INSERT INTO cues (track_id, type, position, length, hotcue) VALUES (?, 7, ?, ?, -1)",
                        (tid, bar(48) * SR * 2, (bar(64) - bar(48)) * SR * 2))
        con.commit()
        con.close()
        self.dbfile = dbfile

    def run_guess(self, *args):
        cfg = mock.Mock(mixxx_db=self.tmp / "not-this.sqlite")
        with mock.patch.object(guess.host, "load_config", return_value=cfg), \
                mock.patch.object(guess, "state_folder", return_value=self.tmp / "state"), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(guess.main(["--db", str(self.dbfile), "-j", "1", *args]), 0)
        return json.loads((self.tmp / "state" / "guesses.json").read_text())

    def check(self, out):
        self.assertEqual(list(out), ["4"])
        seconds = out["4"]["seconds"]
        self.assertEqual(len(seconds), 4)
        self.assertEqual(seconds, sorted(seconds))
        self.assertTrue(any(abs(s - bar(16)) < 60 / BPM for s in seconds))
        self.assertLessEqual(out["4"]["intro"], seconds[0] + 60 / BPM)  # at or before the first cue
        self.assertGreater(out["4"]["outro"], seconds[-1])  # after the last

    def test_guesses_unmarked_tracks_from_marked_ones(self):
        self.check(self.run_guess("--model", "scratch"))

    def shipped(self):
        """Rows exported from the marked tracks, standing in for the shipped default.npz."""
        con = guess.db.connect(self.dbfile)
        prepared = [markers.prepare(t) for t in markers.marked_tracks(con)]
        con.close()
        npz = self.tmp / "shipped.npz"
        training.save(npz, training.rows(prepared))
        return mock.patch.object(training, "DEFAULT", npz)

    def test_prepare_cache(self):
        con = guess.db.connect(self.dbfile)
        t = {**markers.marked_tracks(con)[0], "prepared": self.tmp / "prepared"}
        con.close()
        fresh = markers.prepare(t)
        with mock.patch.object(markers, "_prepare", side_effect=AssertionError("not cached")):
            kept = markers.prepare(t)
        self.assertEqual(sorted(kept), sorted(fresh))
        for k in fresh:
            np.testing.assert_array_equal(kept[k], fresh[k]) if k in markers._ARRAYS else self.assertEqual(kept[k], fresh[k])
        t["cues"] = t["cues"][:-1] + [t["cues"][-1] + 1]  # a moved cue: analysed again, the old file replaced
        markers.prepare(t)
        self.assertEqual(len(list((self.tmp / "prepared").glob(f"{t['id']}-*.npz"))), 1)

    def test_shipped_rows_alone_and_built_on(self):
        with self.shipped():
            self.assertEqual(training.load()["tracks"], 3)
            self.check(self.run_guess("--model", "default"))
            (self.tmp / "state" / "guesses.json").unlink()
            self.check(self.run_guess("--model", "build"))

    def test_rows_from_other_features_are_refused(self):
        with self.shipped(), mock.patch.object(training.ranker, "FEATURES", training.ranker.FEATURES + ("new",)), \
                self.assertRaises(ValueError):
            training.load()

    def test_refuses_the_live_db(self):
        cfg = mock.Mock(mixxx_db=Path("/tmp/live.sqlite"))
        with mock.patch.object(guess.host, "load_config", return_value=cfg), self.assertRaises(SystemExit):
            guess.main(["--db", "/tmp/live.sqlite"])


if __name__ == "__main__":
    unittest.main()
