"""Behaviour of rivals.py and recall.py without a simulator."""

import unittest
import test_remember  # brings Isaac Gym, which must come before torch
import torch
from estimate import Estimates
from recall import Recalls
from rivals import Both, Direct, both
from speeds import Estimated
from students import answers, learn, whole
from tracker import Tracker


class DrivingTest(unittest.TestCase):
    def drive(self, net, kind, ask=None):
        said, judged = test_remember.RemembersTest.drive(self, net, ask, kind)
        self.assertLess(
            (said - judged).abs().max(), 1e-5
        )  # what it says while it drives, and what it said of the same steps when it was judged

    def test_the_memory_network_says_the_same_as_when_it_was_judged_and_the_search_leaves_its_memory_alone(self):
        def play(chosen, x, said):  # named as in the official program
            where_recovery = torch.tensor([0, 2])
            tried = x[where_recovery].clone().requires_grad_()
            value = chosen(tried)[:, 0]
            value.sum().backward()
            self.assertTrue((tried.grad != 0).any(1).all())
            self.assertLess(
                (value - said[where_recovery]).abs().max(), 1e-5
            )  # the present speed tried again gives the present answer

        self.drive(Direct, Recalls, play)

    def test_the_tracker_says_the_same_as_when_it_was_judged(self):
        self.drive(lambda numbers: Estimated(Tracker(), torch.nn.Linear(41, 1)), Estimates)


class LearnTest(unittest.TestCase):
    def test_it_learns_the_danger_and_the_speeds_together(self):
        torch.manual_seed(1)
        time = torch.arange(21)[:, None] * 0.02
        speed = torch.rand(400) * 2 - 1
        ray = (
            3 + torch.rand(400) - speed * time
        )  # one obstacle ahead of a robot that stands still; the danger is half its speed
        numbers = torch.zeros(21, 400, 30)
        numbers[..., 19:] = torch.tensor(6.0).log2()
        numbers[..., 24] = ray.log2()
        aim = torch.zeros(21, 400, 23)
        aim[..., 0] = speed / 2
        aim[..., 11] = -speed
        done = torch.zeros(21, 400, dtype=torch.bool)
        done[[0, 20]] = True
        runs = whole(done)
        net = Direct(numbers)
        learn(Both(net), both, numbers, aim, runs, rounds=40, batch=100)
        value = answers(net, numbers, runs)[1:]
        self.assertLess((value[3:] - aim[4:, :, 0]).abs().mean(), 0.05)
        with torch.no_grad():
            self.assertLess((Both(net)(numbers[1:])[3:, :, 11] + speed).abs().mean(), 0.1)


if __name__ == "__main__":
    unittest.main()
