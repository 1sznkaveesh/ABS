"""Behaviour of drives.py."""

import unittest
from drives import score


class ScoreTest(unittest.TestCase):
    curve = [(40.0, 20.0), (50.0, 24.0), (60.0, 34.0), (58.0, 40.0)]  # arrives, collides, from many alarms to few

    def test_between_two_levels_it_lies_on_the_straight_line(self):
        self.assertAlmostEqual(score(self.curve, 55.0), 29.0)

    def test_more_arrivals_than_asked_for_count_too(self):
        self.assertEqual(score(self.curve, 30.0), 20.0)
        self.assertEqual(score([(70.0, 25.0), (60.0, 30.0)], 50.0), 25.0)

    def test_a_network_that_never_arrives_that_often_has_no_score(self):
        self.assertEqual(score(self.curve, 61.0), float("inf"))


if __name__ == "__main__":
    unittest.main()
