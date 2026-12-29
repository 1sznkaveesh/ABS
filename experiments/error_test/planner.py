"""Remembering obstacles and planning ways around them, for many robots at once. In metres around the goal, which
is at 0, 0.
"""

import numpy as np, torch
import torch.nn.functional as F

CELL, KEEP, LIKE, AHEAD = 0.1, 0.35, 0.6, 2.0  # metres; a way keeps KEEP from the surface of obstacles and prefers LIKE
LOW, SIZE, GOAL = (-9.0, -4.5), (105, 90), (90, 45)  # the first cell, the number of cells, and the cell of the goal
HIT, MISS, LEAST, MOST = (
    0.85,
    -0.4,
    -2.0,
    3.5,
)  # evidence for an obstacle in a cell, with the values of OctoMap (Hornung et al. 2013)
MOVES = [(1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
INF = float("inf")


def cells(device):
    """The centre of every cell."""
    return torch.stack(
        torch.meshgrid(
            *[low + CELL * torch.arange(size, device=device) for low, size in zip(LOW, SIZE)], indexing="ij"
        ),
        -1,
    )


def cell_of(points):
    """The number of the cell each point is in, and whether it is on the map."""
    i = ((points - torch.tensor(LOW, device=points.device)) / CELL).round().long()
    size = torch.tensor(SIZE, device=points.device)
    inside = ((i >= 0) & (i < size)).all(-1)
    i = torch.minimum(i.clamp(min=0), size - 1)
    return i[..., 0] * SIZE[1] + i[..., 1], inside


def neighbours(a):
    """What each cell's eight neighbours hold; nothing lies beyond the edge of the map."""
    a = F.pad(a, (1, 1, 1, 1), value=INF)
    return torch.stack([a[:, 1 + dx : 1 + dx + SIZE[0], 1 + dy : 1 + dy + SIZE[1]] for dx, dy in MOVES], 1)


class Memory:
    """What each robot remembers: evidence for an obstacle in every cell, from the rays alone. It believes ends up
    to `ends` metres away and passes up to `passes`.
    With `noise`, the known error of the rays in log2, a ray speaks only for free cells it passes for certain:
    up to twice the noise before its end.
    """

    def __init__(self, robots, ends, passes, noise, device):
        self.evidence, self.ends, self.passes, self.certain = (
            torch.zeros(robots, *SIZE, device=device),
            ends,
            passes,
            2 ** (-2 * noise),
        )

    def forget(self, robots):
        self.evidence[robots] = 0

    def add(self, start, angles, rays):
        """A ray speaks for an obstacle in the cell where it ends and against one in the cells before it."""
        n = len(rays)
        far = torch.arange(0, self.passes, CELL / 2, device=rays.device)
        way = torch.stack([torch.cos(angles), torch.sin(angles)], -1)
        robot = torch.arange(n, device=rays.device)[:, None]
        news = torch.zeros(n, SIZE[0] * SIZE[1], device=rays.device)
        for distance, which, value in (
            (far.expand(*rays.shape, -1), far < self.certain * rays[..., None] - CELL, MISS),
            (rays[..., None], rays[..., None] < self.ends, HIT),
        ):  # an end counts more than a pass
            cell, inside = cell_of(start[:, None, None] + distance[..., None] * way[:, :, None])
            which = which & inside
            news[robot[..., None].expand_as(cell)[which], cell[which]] = value
        self.evidence = (self.evidence + news.view_as(self.evidence)).clamp(LEAST, MOST)

    def clearance(self, robots):
        """How far every cell is from the nearest one that holds an obstacle. Distances beyond LIKE do not matter
        and are not all found.
        """
        reach = int(np.ceil(LIKE / CELL))
        squares = torch.arange(-reach, reach + 1, device=self.evidence.device) ** 2
        d = torch.where(self.evidence[robots] > 0, 0.0, INF)
        for axis, pad in ((1, (0, 0, reach, reach)), (2, (reach, reach))):
            d = (F.pad(d, pad, value=INF).unfold(axis, 2 * reach + 1, 1) + squares).amin(-1)
        return CELL * d.sqrt()


def clearance_known(obstacles, radius):
    """The same when the true places of all obstacles are known."""
    return torch.cdist(cells(obstacles.device).view(1, -1, 2), obstacles).amin(-1).view(-1, *SIZE) - radius


def line_free(at, clearance):
    """Whether the straight line from the robot to the goal keeps KEEP."""
    cell, _ = cell_of(at[:, None] * torch.linspace(0, 1, 2 * max(SIZE), device=at.device)[:, None])
    return clearance.flatten(1).gather(1, cell).amin(1) >= KEEP


class Ways:
    """The best ways to the goal from everywhere: the shortest that keep KEEP, counting steps closer than LIKE as
    up to twice as long.
    """

    def __init__(self, clearance):
        cost = 1 + ((LIKE - clearance) / (LIKE - KEEP)).clamp(0, 1)
        cost[clearance < KEEP] = INF
        self.step = CELL * torch.tensor([np.hypot(*m) for m in MOVES], dtype=torch.float, device=cost.device)
        self.costs = self.step[:, None, None] * (neighbours(cost) + cost[:, None]) / 2
        self.length = torch.full_like(cost, INF)
        self.length[:, GOAL[0], GOAL[1]] = 0
        before = None
        while before is None or not torch.equal(before, self.length):
            before = self.length
            for _ in range(20):
                self.length = torch.minimum(self.length, (neighbours(self.length) + self.costs).amin(1))

    def ahead(self, at):
        """The point AHEAD metres along the way, which begins at the open place nearest to the robot."""
        away = (cells(at.device) - at[:, None, None]).norm(dim=-1)
        away[self.length.isinf()] = INF
        gone, cell = away.flatten(1).min(1)
        best = (neighbours(self.length) + self.costs).argmin(1).flatten(1)
        length = self.length.flatten(1)
        jump = torch.tensor([dx * SIZE[1] + dy for dx, dy in MOVES], device=at.device)
        for _ in range(int(AHEAD / CELL)):
            move = best.gather(1, cell[:, None])[:, 0]
            going = (gone < AHEAD) & (length.gather(1, cell[:, None])[:, 0] > 0)
            cell = cell + jump[move] * going
            gone = gone + self.step[move] * going
        return cells(at.device).view(-1, 2)[cell]
