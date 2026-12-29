"""record_episodes.py with the errors of a real robot, for the original system and for planners that give stuck
robots a temporary goal.
SYSTEM is original, random, memory (knows what its rays have shown it), close (the same, but believes only what
is close) or whole (knows where all obstacles are). ERRORS is a JSON dictionary, see `errors` in common.sh. The
official programs are not changed.
"""

import json, os, runpy, sys
from collections import deque
import isaacgym  # noqa: F401  must come before torch
import numpy as np, torch
from isaacgym import gymtorch
from legged_gym.envs.base import legged_robot_pos
from errors import Drift, Movers, Rays, turned
from planner import AHEAD, Memory, Ways, clearance_known, line_free

SECOND = 50  # steps
BELIEVED = {
    "memory": (6.0, 6.0),
    "close": (2.5, 3.0),
}  # metres up to which the ends and the passes of rays are believed: all of them, or as in the maps of ROS (costmap_2d) by default


class Test:
    """Takes the place of env.compute_observations."""

    def __init__(self, env, system, errors, seed):
        self.env, self.system, self.observe, self.step = env, system, env.compute_observations, 0
        n, device = env.num_envs, env.device
        self.obstacles = len(env.root_states_obj)
        random = lambda i: torch.Generator(device).manual_seed(
            10 * seed + i
        )  # one for each error, so that switching one on does not change the others
        self.drifts = errors["drift"] > 0 or errors["turn"] > 0
        self.drift = Drift(n, errors["drift"], errors["turn"], random(0))
        self.movers = (
            Movers(n, self.obstacles, errors["speed"], errors["moving"], random(1)) if errors["speed"] else None
        )
        self.rays = Rays(legged_robot_pos.circle_ray_query, self.obstacles, errors, env.dt, random(2))
        legged_robot_pos.circle_ray_query = self.rays
        self.chance = random(3)
        self.places = torch.zeros(n, self.obstacles, 2, device=device)
        self.memory = Memory(n, *BELIEVED[system], errors["noise"], device) if system in BELIEVED else None
        self.views = deque(maxlen=errors["delay"] + 1)
        self.value = torch.full((n,), -1.0, device=device)
        self.on, self.finished = torch.zeros(2, n, dtype=torch.bool, device=device)
        self.until = torch.zeros(n, device=device)
        self.told = torch.zeros(n, 2, device=device)
        self.past, self.recovery = torch.full((SECOND + 1, n, 2), torch.inf, device=device), torch.zeros(
            SECOND + 1, n, dtype=torch.bool, device=device
        )
        self.first = {
            k: torch.zeros(n, *size, device=device)
            for k, size in {"believed": (2,), "heading_off": (), "closest": (), "time_guided": ()}.items()
        }
        self.now = {k: v.clone() for k, v in self.first.items()}

    def heard(self, network, inputs, value):
        """The safety network's answer for all robots, which decides who is in control. The recovery search asks it
        too, with inputs that need a gradient.
        """
        if len(value) == self.env.num_envs and not inputs[0].requires_grad:
            self.value = value.detach()[:, 0]

    def __call__(self):
        env = self.env
        goal = env.position_targets[:, :2]
        true = env.root_states[:, :2] - goal
        x, y, z, w = env.base_quat.T
        heading = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        new = (
            env.timer_left > env.max_episode_length_s - 1e-3 if self.step else torch.ones_like(self.on)
        )  # the clock already runs at the first call
        self.note(new)
        if self.movers:
            self.move(new)
        at, off = self.drift(true, new)
        heading = heading + off
        self.past[:, new] = torch.inf
        self.recovery[:, new] = False
        self.on &= ~new
        if self.memory:
            self.memory.forget(new)
        self.past = self.past.roll(-1, 0)
        self.past[-1] = at
        self.recovery = self.recovery.roll(-1, 0)
        self.recovery[-1] = (self.value > -0.05) & ~new
        if self.system != "original":
            self.guide(at, off, true, goal)
        if self.drifts:
            self.tell(torch.ones_like(self.on), torch.zeros_like(at), at, heading, env.heading_targets[:, 0] - heading)
        self.tell(self.on, self.told, at, heading)
        self.observe()
        self.views.append(
            (at + turned(torch.cat([env.ray2d_x0, env.ray2d_y0], 1), heading), heading[:, None] + env.ray2d_thetas)
        )  # rays that are late belong to where the robot was
        if self.memory:
            self.memory.add(*self.views[0], self.rays.recent[0])
        places = torch.stack([o[:, :2] for o in env.root_states_obj], 1) - goal[:, None]
        close = (places - true[:, None]).norm(dim=-1).amin(1)
        self.now = {
            "believed": at,
            "heading_off": off,
            "closest": torch.where(new, close, torch.minimum(close, self.now["closest"])),
            "time_guided": torch.where(new, 0.0, self.now["time_guided"]) + self.on * env.dt,
        }
        self.step += 1

    def guide(self, at, off, true, goal):
        """Give robots that are stuck a temporary goal until the straight line to the real one is free, or for a
        second if it is random.
        """
        if self.system == "random":
            self.on &= self.step < self.until
        begin = (
            ~self.on & ((self.past - at).norm(dim=-1) <= 0.5).all(0) & self.recovery.any(0) & (at.norm(dim=1) > 0.65)
        )
        if self.system == "random":
            angle = 2 * torch.pi * torch.rand(len(at), generator=self.chance, device=at.device)
            self.told = torch.where(
                begin[:, None], at + AHEAD * torch.stack([torch.cos(angle), torch.sin(angle)], -1), self.told
            )
            self.until = torch.where(begin, self.step + SECOND, self.until)
            self.on |= begin
            return
        robots = (begin | self.on & (self.step % 5 == 0)).nonzero()[:, 0]  # new goals for everyone 10 times a second
        if not len(robots):
            return
        if self.memory:
            clearance = self.memory.clearance(robots)
        else:
            clearance = clearance_known(
                at[robots, None]
                + turned(
                    torch.stack([o[robots, :2] for o in self.env.root_states_obj], 1)
                    - goal[robots, None]
                    - true[robots, None],
                    off[robots, None],
                ),
                0.4,
            )  # where they are for a robot that believes it is at `at`
        self.told[robots] = Ways(clearance).ahead(at[robots])
        self.on[robots] = ~line_free(at[robots], clearance)

    def tell(self, robots, target, at, heading, face=None):
        """Put a goal where the official code puts it: ahead, to the left, and the direction to face, all as the
        robot sees them. Temporary goals are to be faced.
        """
        ahead = turned(target - at, -heading)
        face = torch.atan2(ahead[:, 1], ahead[:, 0]) if face is None else torch.atan2(torch.sin(face), torch.cos(face))
        self.env.commands[:, :3] = torch.where(
            robots[:, None], torch.cat([ahead, face[:, None]], 1), self.env.commands[:, :3]
        )

    def move(self, new):
        """Set the obstacles where they are one step later. In the simulator they cannot move by themselves, and
        those that touch push each other away, so their places are kept here.
        Robots that have just been put back are set again, because only the last call before a step counts.
        """
        env = self.env
        origin = env.env_origins[:, None, :2]
        placed = torch.stack([o[:, :2] for o in env.root_states_obj], 1) - origin
        self.places = self.movers(torch.where(new[:, None, None], placed, self.places), new, env.dt)
        for i, o in enumerate(env.root_states_obj):
            o[:, :2] = self.places[:, i] + origin[:, 0]
        actor = torch.arange(env.num_envs * (1 + self.obstacles), device=env.device, dtype=torch.int32)
        which = actor[(actor % (1 + self.obstacles) > 0) | new.repeat_interleave(1 + self.obstacles)]
        env.gym.set_actor_root_state_tensor_indexed(
            env.sim, gymtorch.unwrap_tensor(env.root_states_all), gymtorch.unwrap_tensor(which), len(which)
        )

    def note(self, new):
        """Keep what is known at the end of every robot's first episode, and write it when all have finished."""
        ends = new & ~self.finished if self.step else torch.zeros_like(new)
        for k, v in self.first.items():
            v[ends] = self.now[k][ends]
        if ends.any() and (self.finished | ends).all():
            np.savez_compressed(
                os.environ["RECORD_TO"].replace(".npz", ".first.npz"),
                **{k: v.cpu().numpy() for k, v in self.first.items()},
            )
        self.finished |= ends


def main():
    sys.path.insert(0, os.path.join(os.environ["ABS_GYM"], "scripts"))
    import testbed

    make, load, tests = testbed.task_registry.make_env, torch.load, []

    def tested(*a, **k):
        env, config = make(*a, **k)
        tests.append(Test(env, os.environ["SYSTEM"], json.loads(os.environ["ERRORS"]), int(os.environ["EVAL_SEED"])))
        env.compute_observations = tests[0]
        return env, config

    def heard(path, *a, **k):
        found = load(path, *a, **k)
        if "/RA/" in str(path):
            found.register_forward_hook(tests[0].heard)
        return found

    testbed.task_registry.make_env, torch.load = tested, heard
    runpy.run_path(os.path.join(os.environ["SCRIPTS"], "record_episodes.py"), run_name="__main__")


if __name__ == "__main__":
    main()
