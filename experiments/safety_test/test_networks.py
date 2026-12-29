"""Behaviour of networks.py on small worlds that can be worked out by hand."""

import math, types, unittest
import torch, torch.nn as nn
from networks import Inputs, SEES, Learners, values, whole_runs


def official():
    torch.manual_seed(1)
    return nn.Sequential(nn.Linear(19, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1), nn.Tanh())


class World:
    """A stand-in for the environment with one robot and two obstacles. The last six rays hit obstacle 0, obstacle
    1 is behind the robot.
    """

    def __init__(self):
        self.step, self.at, self.heading, self.distance, self.velocity = 0, [0.0, 0.0], 0.0, 3.0, [0.0, 0.0]
        self.obs_buf = torch.zeros(1, 61)
        self.program = types.SimpleNamespace(
            circle_ray_query=lambda obstacle: (
                torch.tensor([[6.0] * 5 + [self.distance] * 6]) if obstacle == 0 else torch.full((1, 11), 6.0)
            )
        )

    def compute_observations(self):
        self.obs_buf[0, -11:] = torch.minimum(*[self.program.circle_ray_query(obstacle) for obstacle in (0, 1)]).log2()

    def look(self, inputs):
        self.root_states = torch.tensor([[*self.at, 0.3]])
        self.base_quat = torch.tensor([[0.0, 0.0, math.sin(self.heading / 2), math.cos(self.heading / 2)]])
        self.episode_length_buf = torch.tensor([self.step])
        inputs()
        self.step += 1
        return inputs.now[0]


def world():
    env = World()
    return env, Inputs(env, env.program, lambda: torch.tensor([[env.velocity, [9.0, 9.0]]]))


class WholeRunsTest(unittest.TestCase):
    def test_after_leaving_the_goal_a_run_that_crashes_is_unsafe_and_before_that_it_was_safe(self):
        #         on the way, at the goal, away again, crash | on the way, end of the record
        crash = torch.tensor([[-1.0], [-1.0], [-1.0], [1.0], [-1.0], [-1.0]])
        goal = torch.tensor([[0.8], [-0.5], [0.6], [0.7], [0.9], [0.8]])
        done = torch.tensor([[False], [False], [False], [True], [False], [False]])
        value, known = whole_runs(crash, goal, done)
        self.assertEqual([round(v, 3) for v in value[:4, 0].tolist()], [-0.5, -0.5, 0.6, 1.0])
        self.assertEqual(known[:, 0].tolist(), [True, True, True, True, False, False])

    def test_a_run_that_ends_without_goal_or_crash_is_worth_its_closest_approach(self):
        value, known = whole_runs(
            -torch.ones(3, 1), torch.tensor([[0.9], [0.3], [0.5]]), torch.tensor([[False], [False], [True]])
        )
        self.assertEqual([round(v, 3) for v in value[:, 0].tolist()], [0.3, 0.3, 0.5])
        self.assertTrue(known.all())


class InputsTest(unittest.TestCase):
    def test_sees_how_far_an_obstacle_was_and_how_the_robot_has_moved_since(self):
        env, inputs = world()
        for step in range(30):
            env.at, env.heading, env.distance = [1.0, 2.0 + 0.02 * step], math.pi / 2, 3.0 - 0.02 * step
            now = env.look(inputs)  # walks 1 m/s ahead, which is to the north
        past = now[:56].reshape(4, 14)
        for frame, steps in zip(past, (5, 10, 15, 20)):
            self.assertAlmostEqual(2 ** frame[5].item(), 3.0 - 0.02 * (29 - steps), places=4)
            for have, want in zip(frame[11:].tolist(), (-0.02 * steps, 0.0, 0.0)):
                self.assertAlmostEqual(have, want, places=4)  # it was that much further back

    def test_a_new_run_knows_nothing_of_the_last_one(self):
        env, inputs = world()
        for step in range(30):
            env.at = [0.1 * step, 0.0]
            env.look(inputs)
        env.step, env.at, env.distance = 0, [0.0, 0.0], 5.0
        env.look(inputs)
        env.distance = 4.0
        now = env.look(inputs)
        past = now[:56].reshape(4, 14)
        self.assertTrue(torch.allclose(past[:, 5:11], torch.full((4, 6), 2.0)))
        self.assertEqual(past[:, 11:].abs().max(), 0)

    def test_true_speed_is_that_of_the_obstacle_hit_in_the_directions_of_the_robot(self):
        env, inputs = world()
        env.heading, env.velocity = math.pi / 2, [1.0, 0.0]
        now = env.look(inputs)
        speed = now[56:].reshape(11, 2)  # looks north, the obstacle walks east: to the robot's right
        self.assertEqual(speed[:5].abs().max(), 0)
        self.assertTrue(torch.allclose(speed[5:], torch.tensor([0.0, -1.0]).expand(6, 2), atol=1e-6))


class LearnersTest(unittest.TestCase):
    def records(self):
        torch.manual_seed(2)
        s = torch.randn(1001, 3, 97)
        g = torch.where(torch.rand(1001, 3) < 0.02, 1.0, -1.0)
        return s, g, torch.rand(1001, 3) * 2 - 1, g > 0

    def test_all_begin_as_the_official_network_whatever_they_see(self):
        net = official()
        learners = Learners(net)
        s = self.records()[0]
        for v in values(learners.networks, s).unbind(-1):
            self.assertTrue(torch.allclose(v, net(s[..., :19]).squeeze(-1), atol=1e-6))
        self.assertEqual(len(learners.networks), 12)
        self.assertEqual([len(SEES[k]) for k in ("now", "past", "truth")], [19, 75, 41])

    def test_the_official_one_learns_exactly_as_in_the_official_program(self):
        net = official()
        learners = Learners(net)
        s, g, l, done = self.records()
        learners.learn(s, g, l, done)
        optimizer = torch.optim.SGD(net.parameters(), lr=0.002, momentum=0.0)  # from here on the lines of testbed.py
        for start in range(0, 1000, 200):
            old = net(s[start : start + 200, :, :19]).squeeze(-1)
            with torch.no_grad():
                new = (
                    net(s[start + 1 : start + 201, :, :19]).squeeze(-1) * (~done[start + 1 : start + 201])
                    + 1.0 * done[start + 1 : start + 201]
                )
                aim = 0.999999 * torch.maximum(
                    g[start + 1 : start + 201], torch.minimum(l[start : start + 200], new)
                ) + (1 - 0.999999) * torch.maximum(l[start : start + 200], g[start + 1 : start + 201])
            loss = 100 * torch.mean(torch.square(old - aim))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
        for ours, theirs in zip(learners.networks["now step SGD"].parameters(), net.parameters()):
            self.assertTrue(torch.equal(ours, theirs))

    def test_every_network_learns_and_only_from_what_it_may_see(self):
        learners = Learners(official())
        s, g, l, done = self.records()
        before = values(learners.networks, s)
        learners.learn(s, g, l, done)
        after = values(learners.networks, s)
        self.assertTrue(((after - before).abs().amax((0, 1)) > 0).all())
        s[..., 19:] += 1
        changed = (values(learners.networks, s) - after).abs().amax((0, 1)) > 0
        self.assertEqual(
            [n for n, c in zip(learners.networks, changed.tolist()) if not c],
            [n for n in learners.networks if n.startswith("now")],
        )


if __name__ == "__main__":
    unittest.main()
