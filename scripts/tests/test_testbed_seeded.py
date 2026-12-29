"""Behaviour of testbed_seeded.py, run as a command with a stand-in for the official test program."""

import os, subprocess, sys, unittest

HERE = os.path.dirname(os.path.abspath(__file__))


def numbers(seed):
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        PYTHONPATH=f"{HERE}/fakes",
        ABS_GYM=f"{HERE}/fakes/gym",
        EVAL_SEED=str(seed),
    )
    p = subprocess.run(
        [sys.executable, f"{HERE}/../testbed_seeded.py"], env=env, capture_output=True, text=True, timeout=60
    )
    return next(l for l in p.stdout.splitlines() if l.startswith("random numbers"))


class SeedTest(unittest.TestCase):
    def test_every_evaluation_seed_gives_its_own_test_and_the_same_seed_the_same_one(self):
        self.assertEqual(numbers(21), numbers(21))
        self.assertEqual(len({numbers(s) for s in (21, 22, 23)}), 3)


if __name__ == "__main__":
    unittest.main()
