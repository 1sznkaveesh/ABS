"""RecoveryScore: first N episodes per robot; a fall is an ended episode that is not a time-out; speed errors come
from the last steps of survived episodes only.
"""

import os, sys, unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from recovery_score import RecoveryScore


class RecoveryScoreTest(unittest.TestCase):
    def feed(self, score, steps):
        for done, timeout, speed, yaw in steps:
            score.update(np.array(done, bool), np.array(timeout, bool), np.array(speed, float), np.array(yaw, float))

    def test_falls_and_survivals_are_counted_once_each(self):
        s = RecoveryScore(robots=2, episodes=1, tail=2)
        self.feed(
            s,
            [
                ([0, 0], [0, 0], [9, 1], [9, 0.1]),
                ([1, 0], [0, 0], [9, 3], [9, 0.3]),
                ([0, 1], [0, 1], [9, 99], [9, 99]),
            ],
        )
        r = s.result()
        self.assertTrue(s.finished)
        self.assertEqual((r["episodes"], r["falls"], r["fall_rate"]), (2, 1, 0.5))

    def test_errors_use_only_the_last_steps_and_only_survived_episodes(self):
        s = RecoveryScore(
            robots=2, episodes=1, tail=2
        )  # robot 0 falls with an error of 9; robot 1 survives: 50, then 1 and 3; the step that ends it is already the next episode
        self.feed(
            s,
            [
                ([0, 0], [0, 0], [9, 50], [9, 50]),
                ([0, 0], [0, 0], [9, 1], [9, 0.1]),
                ([1, 0], [0, 0], [9, 3], [9, 0.3]),
                ([0, 1], [0, 1], [9, 99], [9, 99]),
            ],
        )
        r = s.result()
        self.assertAlmostEqual(r["speed_error"], 2.0)
        self.assertAlmostEqual(r["yaw_error"], 0.2)

    def test_episodes_after_the_quota_do_not_count(self):
        s = RecoveryScore(robots=2, episodes=1, tail=1)
        self.feed(
            s, [([1, 0], [0, 0], [1, 1], [1, 1]), ([1, 0], [0, 0], [1, 1], [1, 1]), ([1, 0], [0, 0], [1, 1], [1, 1])]
        )
        self.assertFalse(s.finished)
        self.feed(s, [([0, 1], [0, 1], [1, 1], [1, 1])])
        self.assertTrue(s.finished)
        self.assertEqual((s.result()["episodes"], s.result()["falls"]), (2, 1))


if __name__ == "__main__":
    unittest.main()
