"""Behaviour of verdict.py."""

import unittest
from verdict import passes


class MarkTest(unittest.TestCase):
    def test_three_points_fewer_on_average_and_fewer_with_every_policy(self):
        self.assertTrue(passes([20.0, 20.0, 20.0], [23.0, 23.0, 23.0]))
        self.assertTrue(passes([20.0, 20.0, 20.0], [21.0, 22.0, 27.0]))
        self.assertFalse(passes([20.0, 20.0, 20.0], [22.0, 23.0, 23.0]))
        self.assertFalse(passes([20.0, 20.0, 20.0], [19.0, 30.0, 30.0]))

    def test_a_rival_that_never_arrives_often_enough_is_beaten_and_so_are_we(self):
        self.assertTrue(passes([20.0, 20.0, 20.0], [float("inf")] * 3))
        self.assertFalse(passes([20.0, float("inf"), 20.0], [30.0, 30.0, 30.0]))


if __name__ == "__main__":
    unittest.main()
