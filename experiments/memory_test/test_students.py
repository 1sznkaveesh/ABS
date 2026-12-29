"""Behaviour of students.py on small worlds."""

import unittest
import torch
from students import Memory, Present, answers, learn, soon, squared, whole


class RunsTest(unittest.TestCase):
    def test_only_runs_that_begin_and_end_in_the_record_count(self):
        done = torch.zeros(12, 2, dtype=torch.bool)
        done[[2, 6, 9], 0] = True
        done[4, 1] = True
        self.assertEqual(whole(done).tolist(), [[3, 6, 0], [7, 9, 0]])

    def test_answers_are_put_back_where_they_belong_and_use_nothing_from_other_runs(self):
        numbers = torch.arange(24.0).reshape(12, 2, 1).repeat(1, 1, 19)
        done = torch.zeros(12, 2, dtype=torch.bool)
        done[[2, 6, 9], 0] = True

        class Sum(torch.nn.Module):
            def forward(self, x):
                return x[..., 0].cumsum(0)

        out = answers(Sum(), numbers, whole(done))
        self.assertEqual(out[3:10, 0].tolist(), [6, 14, 24, 36, 14, 30, 48])
        self.assertTrue(out[:3].isnan().all() and out[10:].isnan().all() and out[:, 1].isnan().all())

    def test_a_hit_is_soon_only_in_the_steps_just_before_it_and_in_the_same_run(self):
        done, hit = torch.zeros(2, 10, 1, dtype=torch.bool)
        done[[2, 8]] = True
        hit[8] = True
        self.assertEqual(soon(hit, done, 3)[:, 0].tolist(), [-1, -1, -1, -1, -1, -1, 1, 1, 1, -1])
        self.assertEqual(soon(hit, done, 20)[:, 0].tolist(), [-1, -1, -1, 1, 1, 1, 1, 1, 1, -1])


class LearnTest(unittest.TestCase):
    def world(self, target):
        """400 robots with runs of 10 steps. What is to be learned was shown only in the first step."""
        torch.manual_seed(1)
        numbers = torch.zeros(41, 400, 19)
        done = torch.zeros(41, 400, dtype=torch.bool)
        done[::10] = True
        numbers[1::10, :, 0] = torch.rand(4, 400) * 2 - 1
        shown = numbers[1::10, :, 0].repeat_interleave(10, 0)
        aim = torch.zeros(41, 400)
        aim[1:] = target(shown)
        return numbers, aim, whole(done)

    def test_memory_learns_what_only_the_past_tells(self):
        numbers, aim, runs = self.world(lambda shown: shown / 2)
        error = {}
        for net in (Memory(numbers), Present(numbers)):
            learn(net, squared, numbers, aim, runs, rounds=40, batch=200)
            out = answers(net, numbers, runs)
            error[type(net).__name__] = ((out - aim)[1:] ** 2)[5:10].mean().item()
        self.assertLess(error["Memory"], 0.005)
        self.assertGreater(error["Present"], 0.05)


if __name__ == "__main__":
    unittest.main()
