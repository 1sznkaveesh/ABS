"""Behaviour of judged.py on a record worked out by hand."""

import unittest
import numpy as np
from judged import runs, warned


class JudgedTest(unittest.TestCase):
    def record(self):
        """Two robots: a cut-off run, a calm run of 100 steps, a run of 60 steps that ends in a hit, and an
        unfinished one. Only robot 0 saw what hit it. Network 0 warns 0.3 s before the hit, network 1 always
        says the same.
        """
        done = np.zeros((180, 2), bool)
        done[[9, 109, 169]] = True
        crash = np.zeros_like(done)
        crash[169] = True
        seen = np.zeros_like(done)
        seen[140:170, 0] = True
        values = np.zeros((180, 2, 2))
        values[..., 0] = -1
        values[10:110, :, 0] = np.linspace(-1, 0, 100)[:, None]
        values[169 - 15 : 170, 0, 0] = 0.9
        return values, crash, seen, done

    def test_only_whole_runs_count(self):
        self.assertEqual(
            [tuple(map(int, r)) for r in runs(self.record()[3])],
            [(10, 109, 0), (110, 169, 0), (10, 109, 1), (110, 169, 1)],
        )

    def test_warning_time_before_hits_in_view_at_the_same_share_of_false_alarms(self):
        share, hits, limit = warned(*self.record())
        self.assertEqual(hits, 1)
        self.assertAlmostEqual(limit[0], -0.05, places=2)
        self.assertEqual(share[:, 0].tolist(), [0.0, 0.0, 1.0, 1.0])
        self.assertEqual(share[:, 1].tolist(), [0.0] * 4)


if __name__ == "__main__":
    unittest.main()
