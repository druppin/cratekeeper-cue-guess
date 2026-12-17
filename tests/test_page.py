import importlib.util
import unittest

if importlib.util.find_spec("PySide6"):  # Cratekeeper's gui extra: the dashboard only
    from cratekeeper_cue_guess.browser import sure
    from cratekeeper_cue_guess.page import progress


@unittest.skipUnless(importlib.util.find_spec("PySide6"), "needs PySide6 (cratekeeper[gui])")
class Page(unittest.TestCase):
    def test_progress_lines(self):
        self.assertEqual(progress("progress Analysing marked tracks 3/40"), ("Analysing marked tracks", 3, 40))
        self.assertIsNone(progress("Guessed 3, skipped 0"))

    def test_asks_only_about_tracks_with_cues_or_a_guess(self):
        self.assertEqual(sure(["none", "none"]), [])
        self.assertEqual(len(sure(["yours", "review", "review", "guessed", "none"])), 3)
        self.assertIn("2 are in review", sure(["review", "review"])[0])
