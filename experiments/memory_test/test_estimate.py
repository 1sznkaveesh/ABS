"""Behaviour of estimate.py without a simulator."""

import unittest
import test_remember  # brings Isaac Gym, which must come before torch
import torch
from estimate import Estimates
from speeds import Estimated, Speeds


class EstimatesTest(unittest.TestCase):
    def drive(self, robot, ask=None):
        """What the network says while it drives, and what it said of the same steps when it was judged. The safety
        network heeds the robot's own inputs as much as `robot` says.
        """

        def net(numbers):
            safety = torch.nn.Linear(41, 1)
            with torch.no_grad():
                safety.weight[:, :19] *= robot
            return Estimated(Speeds(numbers), safety)

        said, judged = test_remember.RemembersTest.drive(self, net, ask, Estimates)
        self.assertLess((said - judged).abs().max(), 1e-5)

    def test_it_says_the_same_as_when_it_was_judged(self):
        self.drive(1)

    def test_the_search_tries_other_speeds_of_the_robot_but_keeps_those_of_the_obstacles(self):
        def ask(changes):
            def play(chosen, x, said):  # named as in the official program
                where_recovery = torch.tensor([0, 2])
                tried = (x[where_recovery] + 1).requires_grad_()
                value = chosen(tried)[:, 0]
                value.sum().backward()
                self.assertEqual((tried.grad != 0).any(1).all(), changes)
                self.assertEqual((value - said[where_recovery]).abs().max() > 1e-3, changes)

            return play

        self.drive(1, ask(True))
        self.drive(0, ask(False))


if __name__ == "__main__":
    unittest.main()
