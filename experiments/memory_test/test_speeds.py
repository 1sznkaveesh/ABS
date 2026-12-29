"""Behaviour of speeds.py on small worlds."""

import unittest
import torch
from speeds import Speeds, met
from students import learn, squared, whole


class MetTest(unittest.TestCase):
    def test_each_ray_takes_the_speed_of_the_first_obstacle_it_meets(self):
        far_away = [-9.0, 0.0, 1.0, 1.0]
        obstacles = [
            [2.0, 0.0, 0.0, 1.34],
            [5.0, 0.0, 1.34, 0.0],
            [2.0, 2.0, -1.0, 0.5],
            [6.0, -6.0, 1.0, 1.0],
            [-1.0, 0.0, 1.0, 1.0],
            far_away,
            far_away,
            far_away,
        ]  # ahead; hidden behind it; 45 degrees to the left; too far to the right; behind the robot
        numbers = torch.zeros(1, 1, 64)
        numbers[0, 0, 30:62] = torch.tensor(obstacles).flatten()
        found = met(numbers)[0, 0].reshape(11, 2)  # rays from 45 degrees right to 45 degrees left, every 9 degrees
        expected = torch.zeros(11, 2)
        expected[4:7] = torch.tensor([0.0, 1.34])
        expected[10] = torch.tensor([-1.0, 0.5])
        self.assertTrue(torch.allclose(found, expected))


class SpeedsTest(unittest.TestCase):
    def test_it_learns_from_the_past_how_fast_an_obstacle_comes_nearer(self):
        torch.manual_seed(1)
        time = torch.arange(21)[:, None] * 0.02
        speed = torch.rand(400) * 2 - 1
        ray = 3 + torch.rand(400) - speed * time  # one obstacle ahead of a robot that stands still
        numbers = torch.zeros(21, 400, 30)
        numbers[..., 19:] = torch.tensor(6.0).log2()
        numbers[..., 24] = ray.log2()
        aim = torch.zeros(21, 400, 22)
        aim[..., 10] = -speed
        done = torch.zeros(21, 400, dtype=torch.bool)
        done[[0, 20]] = True
        runs = whole(done)
        net = Speeds(numbers)
        learn(net, squared, numbers, aim, runs, rounds=40, batch=100)
        with torch.no_grad():
            error = (net(numbers[1:]) - aim[1:]).abs()
        self.assertGreater(error[0, :, 10].mean(), 0.3)
        self.assertLess(error[2:, :, 10].mean(), 0.1)
        self.assertEqual(
            error[..., [*range(10), *range(12, 22)]].max(), 0
        )  # one look tells nothing, and rays that meet nothing have speed 0


if __name__ == "__main__":
    unittest.main()
