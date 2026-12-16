import unittest

import numpy as np

from cratekeeper_cue_guess import audit


class Audit(unittest.TestCase):
    def test_builds(self):
        bar = 240 / 174
        self.assertIsNone(audit.builds([0, 8 * bar, 40 * bar, 48 * bar], 174))
        self.assertEqual(audit.builds([0, 16 * bar, 96 * bar, 112 * bar], 174), [16.0, 16.0])
        self.assertEqual(audit.builds([0, 8 * bar, 40 * bar], 174), "3 cues")

    def test_off(self):
        grid = np.arange(0, 10, 0.5)  # 120 BPM
        np.testing.assert_allclose(audit.off([1.0, 1.05, 1.25, 1.45], grid), [0, 0.1, 0.5, 0.1])

    def test_severity(self):
        self.assertEqual(audit.severity([16.0, 8.0]), 8)
        self.assertEqual(audit.severity("5 cues"), 99)
        self.assertEqual(audit.severity(0.3), 0.3)


if __name__ == "__main__":
    unittest.main()
