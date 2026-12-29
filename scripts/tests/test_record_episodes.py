"""Behaviour of record_episodes.py, run as a command with a stand-in for the official test program."""

import os, pathlib, subprocess, sys, tempfile, unittest
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def record(episodes, **changes):
    out = f"{tempfile.mkdtemp()}/r.npz"
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        PYTHONPATH=f"{HERE}/fakes",
        ABS_GYM=f"{HERE}/fakes/gym",
        EVAL_SEED="41",
        RECORD_TO=out,
        EPISODES=str(episodes),
        **changes,
    )
    return (
        subprocess.run(
            [sys.executable, f"{HERE}/../record_episodes.py"], env=env, capture_output=True, text=True, timeout=60
        ),
        out,
    )


class RecordTest(unittest.TestCase):
    def test_records_whole_episodes_with_the_outcomes_of_the_official_program(self):
        p, out = record(9)
        self.assertEqual(p.returncode, 0, p.stderr)
        r = np.load(out)
        ended = r["ended"].tolist()
        self.assertEqual(
            ended,
            [[4, 2, 0], [9, 2, 0], [14, 2, 0], [19, 2, 0], [19, 0, 1], [19, 1, 2], [24, 2, 0], [29, 2, 0], [34, 2, 0]],
        )  # last step, robot, collision 0 / reach 1 / timeout 2
        x, y, heading, value, recovery = np.moveaxis(r["steps"], 2, 0)  # relative to the goal
        self.assertAlmostEqual(x[0, 0], -6, places=2)
        self.assertAlmostEqual(x[19, 0], -0.3, places=2)
        self.assertAlmostEqual(x[19, 1], -2, places=2)
        self.assertAlmostEqual(x[20, 0], -6, places=2)
        self.assertEqual(recovery[:4, 1].tolist(), [0, 1, 0, 1])
        self.assertEqual(recovery[:, 0].sum(), 0)
        self.assertAlmostEqual(value[3, 0], -0.5)
        self.assertEqual(y.any() or heading.any(), False)

    def test_obstacles_are_those_of_the_episode_that_ended_not_of_the_next(self):
        p, out = record(3)
        r = np.load(out)
        self.assertEqual(r["obstacles"].shape[1:], (2, 2))
        self.assertEqual(r["obstacles"][:3, 0, 0].tolist(), [-5, -4, -3])  # episodes 0, 1, 2 of robot 2

    def test_goes_on_until_every_robot_has_finished_an_episode(self):
        p, out = record(3)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(
            sorted(set(np.load(out)["ended"][:, 1].tolist())), [0, 1, 2]
        )  # robot 2 alone has three episodes long before the others have one


class OfficialProgramTest(unittest.TestCase):
    def test_has_the_variables_the_recorder_reads(self):
        source = pathlib.Path(HERE, "../../official/training/legged_gym/legged_gym/scripts/testbed.py").read_text()
        play = next(c for c in compile(source, "testbed", "exec").co_consts if getattr(c, "co_name", "") == "play")
        outcomes = ("collision", "reach", "timeout")
        used = (
            ["current_recovery_status", "v_pred"]
            + [f"where_{o}" for o in outcomes]
            + [f"total_n_{o}" for o in outcomes]
        )
        self.assertEqual([n for n in used if n not in play.co_varnames + play.co_cellvars], [])


if __name__ == "__main__":
    unittest.main()
