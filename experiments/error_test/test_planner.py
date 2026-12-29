"""The planner is compared with Dijkstra's method on one map at a time."""

import unittest
import isaacgym  # noqa: F401  must come before torch
import numpy as np, torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import legged_gym.envs  # noqa: F401  must come before legged_gym.utils
from legged_gym.utils.math import circle_ray_query
import planner as p

GPU = "cuda"
ANGLES = torch.arange(-np.pi / 4, np.pi / 4 + 1e-4, np.pi / 20, device=GPU)[None]


def maps(n):
    return np.random.default_rng(0).uniform((-6, -2.5), (-0.8, 2.5), (n, 8, 2))  # the goal itself is free


class Way:
    """The best way to the goal from everywhere on one map, found by Dijkstra's method."""

    def __init__(self, obstacles):
        self.points = p.cells("cpu").numpy().reshape(-1, 2).astype(float)
        near = np.hypot(*np.moveaxis(self.points[:, None] - obstacles, -1, 0)).min(-1) - 0.4
        cost = 1 + ((p.LIKE - near) / (p.LIKE - p.KEEP)).clip(0, 1)
        number = np.where(near >= p.KEEP, np.arange(near.size), -1).reshape(p.SIZE)
        links = []
        for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
            a = number[: p.SIZE[0] - dx, max(0, -dy) : p.SIZE[1] - max(0, dy)]
            b = number[dx:, max(0, dy) : p.SIZE[1] + min(0, dy)]
            i, j = a[(a >= 0) & (b >= 0)], b[(a >= 0) & (b >= 0)]
            links.append((i, j, p.CELL * np.hypot(dx, dy) * (cost[i] + cost[j]) / 2))
        i, j, length = map(np.concatenate, zip(*links))
        self.length, self.next = dijkstra(
            coo_matrix((length, (i, j)), (near.size,) * 2).tocsr(),
            directed=False,
            indices=np.ravel_multi_index(p.GOAL, p.SIZE),
            return_predecessors=True,
        )
        self.open = np.flatnonzero(np.isfinite(self.length))

    def ahead(self, at):
        """The point AHEAD metres along the way that begins at the open place nearest to the robot."""
        i = self.open[np.hypot(*(self.points[self.open] - at).T).argmin()]
        way = [at, self.points[i]]
        while self.next[i] >= 0:
            i = self.next[i]
            way.append(self.points[i])
        gone = np.cumsum(np.hypot(*np.diff(way, axis=0).T))
        return way[1 + min(np.searchsorted(gone, p.AHEAD), len(gone) - 1)]


def look(memory, at, heading, obstacles):
    """One look at round obstacles from a place."""
    rays = torch.stack(
        [
            circle_ray_query(
                torch.zeros(1, 1, device=GPU),
                torch.zeros(1, 1, device=GPU),
                ANGLES + heading,
                torch.tensor([o], device=GPU) - torch.tensor([at], device=GPU),
                0.4,
                0.1,
                6.0,
            )
            for o in obstacles
        ]
    ).amin(0)
    memory.add(torch.tensor([at], device=GPU), ANGLES + heading, rays)


class Planning(unittest.TestCase):
    def setUp(self):
        self.maps = maps(40)
        self.ways = p.Ways(p.clearance_known(torch.tensor(self.maps, dtype=torch.float, device=GPU), 0.4))

    def test_ways_are_as_short_as_dijkstras(self):
        for m, length in zip(self.maps, self.ways.length.cpu().numpy()):
            np.testing.assert_allclose(length.flat, Way(m).length, atol=1e-3)

    def test_the_point_ahead_lies_two_metres_along_a_best_way(self):
        at = np.random.default_rng(2).uniform((-8, -3), (-3, 3), (40, 2))
        told = self.ways.ahead(torch.tensor(at, dtype=torch.float, device=GPU)).cpu().numpy()
        left = (
            lambda i, q: self.ways.length[i]
            .flatten()[p.cell_of(torch.tensor(q, dtype=torch.float, device=GPU))[0]]
            .item()
        )
        for i, (m, a, t) in enumerate(zip(self.maps, at, told)):
            expected = Way(m).ahead(a)
            self.assertGreaterEqual(np.hypot(*(m - t).T).min(), 0.75 - 1e-4)
            self.assertAlmostEqual(
                left(i, t), left(i, expected), delta=2 * p.CELL * np.sqrt(2)
            )  # best ways can be equally long, so the points can differ by a step but not by what is left

    def test_a_goal_that_is_blocked_is_still_the_goal(self):
        ways = p.Ways(p.clearance_known(torch.tensor([[[0.3, 0.0]]], device=GPU), 0.4))
        self.assertTrue(
            torch.allclose(
                ways.ahead(torch.tensor([[-3.0, 0.0]], device=GPU)), torch.zeros(1, 2, device=GPU), atol=1e-5
            )
        )

    def test_line_to_the_goal(self):
        at = torch.tensor([[-6.0, 0.0], [-6.0, 0.0]], device=GPU)
        obstacles = torch.tensor([[[-3.0, 0.7]], [[-3.0, 0.85]]], device=GPU)
        self.assertEqual(p.line_free(at, p.clearance_known(obstacles, 0.4)).tolist(), [False, True])


class Remembering(unittest.TestCase):
    def setUp(self):
        self.memory = p.Memory(1, 6.0, 6.0, 0.0, GPU)

    def held(self):
        return p.cells(GPU)[self.memory.evidence[0] > 0].cpu().numpy()

    def test_one_look_holds_only_the_side_that_is_seen(self):
        look(self.memory, (-6.0, 0.0), 0.0, [(-3.0, 0.0)])
        held = self.held()
        self.assertGreater(len(held), 0)
        np.testing.assert_allclose(np.hypot(*(held - (-3, 0)).T), 0.4, atol=0.08)
        self.assertTrue((held[:, 0] < -3).all())

    def test_all_sides_after_walking_around(self):
        for turn in np.arange(0, 2 * np.pi, 0.05):
            look(self.memory, (-3 + 2 * np.cos(turn), 2 * np.sin(turn)), turn + np.pi, [(-3.0, 0.0)])
        held = self.held()
        np.testing.assert_allclose(np.hypot(*(held - (-3, 0)).T), 0.4, atol=0.12)
        ring = np.arange(0, 2 * np.pi, 0.2)
        surface = np.stack([-3 + 0.4 * np.cos(ring), 0.4 * np.sin(ring)], 1)
        self.assertLess(np.hypot(*np.moveaxis(surface[:, None] - held, -1, 0)).min(1).max(), 0.15)

    def test_an_obstacle_that_left_is_forgotten_when_looked_through(self):
        look(self.memory, (-6.0, 0.0), 0.0, [(-3.0, 0.0)])
        before = len(self.held())
        for _ in range(3):
            look(self.memory, (-6.0, 0.0), 0.0, [(50.0, 0.0)])
        self.assertGreater(before, 0)
        self.assertEqual(len(self.held()), 0)

    def test_nothing_is_remembered_from_a_new_start(self):
        look(self.memory, (-6.0, 0.0), 0.0, [(-3.0, 0.0)])
        self.memory.forget([0])
        self.assertEqual(len(self.held()), 0)

    def test_ends_far_away_are_not_believed_when_told_so(self):
        for ends, held in ((2.5, 0), (3.0, 1)):
            self.memory = p.Memory(1, ends, 3.0, 0.0, GPU)
            look(self.memory, (-6.0, 0.0), 0.0, [(-3.0, 0.0)])
            self.assertEqual(
                min(len(self.held()), 1), held
            )  # its surface is 2.6 m away straight ahead and more to the sides

    def test_noise_leaves_the_cells_before_an_end_undecided(self):
        self.memory = p.Memory(1, 6.0, 6.0, 0.18, GPU)
        look(self.memory, (-6.0, 0.0), 0.0, [(-3.0, 0.0)])
        line = self.memory.evidence[0, :, p.GOAL[1]].cpu().numpy()
        x = p.LOW[0] + p.CELL * np.arange(len(line))
        self.assertAlmostEqual(x[line < 0].max(), -6 + 2.6 * 2**-0.36 - 0.1, delta=0.06)
        self.assertAlmostEqual(x[line > 0].min(), -3.4, delta=0.06)

    def test_clearance(self):
        look(self.memory, (-6.0, 0.0), 0.0, [(-3.0, 0.0)])
        held = self.held()
        found = self.memory.clearance([0])[0].cpu().numpy()
        expected = np.hypot(*np.moveaxis(p.cells(GPU).cpu().numpy()[:, :, None] - held, -1, 0)).min(-1)
        near = expected <= p.LIKE + 1e-4
        np.testing.assert_allclose(found[near], expected[near], atol=1e-4)
        self.assertTrue((found[~near] > p.LIKE).all())
