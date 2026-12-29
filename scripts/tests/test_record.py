"""Behaviour of record.sh, with stand-ins for Python and thus for the simulator."""

import os, subprocess, tempfile, time, unittest

HERE = os.path.dirname(os.path.abspath(__file__))


class Case:
    def __init__(self):
        self.root = tempfile.mkdtemp()
        walk = f"{self.root}/official/training/legged_gym/logs/go1_pos_rough"
        os.makedirs(f"{self.root}/logs")
        os.makedirs(f"{self.root}/official/training/legged_gym/legged_gym")
        for s in (3, 4, 5):
            os.makedirs(f"{walk}/a_agile10k_seed{s}")

    def run(self, **changes):
        env = dict(os.environ, ABS_ROOT=self.root, PYTHON=f"{HERE}/fakes/python", CALLS=f"{self.root}/calls", **changes)
        return subprocess.run(["bash", f"{HERE}/../record.sh"], env=env, capture_output=True, text=True, timeout=20)

    def calls(self):
        return open(f"{self.root}/calls").read().splitlines() if os.path.exists(f"{self.root}/calls") else []


class RecordTest(unittest.TestCase):
    def test_records_each_policy_with_layouts_no_test_uses_and_then_describes_them(self):
        c = Case()
        p = c.run()
        self.assertEqual(p.returncode, 0, p.stderr)
        calls = c.calls()
        self.assertEqual(len(calls), 4)
        for s, call in zip((3, 4, 5), calls):
            self.assertTrue(
                call.startswith("41 ")
                and f"--load_run=a_agile10k_seed{s} " in call
                and "--testRA" in call
                and "--checkpoint=10000" in call,
                call,
            )
        self.assertTrue(calls[3].endswith(f"timeouts.py {c.root}/results/timeouts"))

    def test_a_restart_keeps_finished_recordings_and_a_failure_stops_it(self):
        c = Case()
        self.assertNotEqual(c.run(FAIL="seed4").returncode, 0)
        self.assertEqual(len(c.calls()), 2)
        self.assertEqual(c.run().returncode, 0)
        self.assertEqual(sum("seed3" in x for x in c.calls()), 1)
        self.assertEqual(sum("seed5" in x for x in c.calls()), 1)

    def test_refuses_to_start_while_another_simulation_uses_the_gpu(self):
        c = Case()
        other = subprocess.Popen(["flock", f"{c.root}/logs/gpu.lock", "sleep", "20"])
        time.sleep(0.3)
        try:
            p = c.run()
            self.assertEqual(p.returncode, 1)
            self.assertIn("another simulation is using the GPU", p.stdout)
            self.assertEqual(c.calls(), [])
        finally:
            subprocess.run(["pkill", "-P", str(other.pid)])
            other.wait()


if __name__ == "__main__":
    unittest.main()
