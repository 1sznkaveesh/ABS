"""Record what the robots see, where all obstacles are and what becomes of the robots, in the official training
program with the walking policy alone and a quarter of the obstacles walking. The program is not changed.
Usage: collect.py and the options of the official program. EVAL_SEED is the seed, OUT the beginning of the names
of the files, STEPS the length; NETWORKS, if set, is a file of networks that judge the same steps.
OUT_numbers.npy (step, robot, ...): the 19 official inputs; the 11 rays before the official program shortens
those that reach beyond the goal; for each obstacle, nearest first, its place and its speed, ahead and to the
left of the robot; how near the goal is; whether the step crashes, softened as in the official program.
OUT_flags.npy: whether the step ends the run, whether it crashes, whether the nearest obstacle walks, whether a
ray hits it. OUT_values.npy: what the networks say.
"""

import os
import isaacgym  # noqa: F401  must come before torch
import numpy as np, torch
from errors import turned
from learn import Step, main
from networks import values

CHUNK, SETTLED = 500, 12  # rows written at once; the official program still changes the 10 rows before a crash


class Collect(Step):
    """Takes everything from the official record of the last 1,001 steps, and keeps beside it what is not in there."""

    def begin(self):
        env = self.env
        self.networks = torch.load(os.environ["NETWORKS"]) if "NETWORKS" in os.environ else {}
        self.places = 11 + 4 * len(env.root_states_obj)
        self.written = 0
        self.names = {
            "numbers": (np.float16, 19 + self.places + 2),
            "flags": (np.uint8, 4),
            **({"values": (np.float16, len(self.networks))} if self.networks else {}),
        }

    def notes(self, official):
        """Of the present step: the clear rays, the obstacles, whether the nearest walks and is seen, and what the
        networks say.
        """
        env, see = self.env, self.inputs
        x, y, z, w = env.base_quat.T
        heading = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))[:, None]
        places, speeds = (
            torch.stack([o[:, :2] for o in env.root_states_obj], 1) - env.root_states[:, None, :2],
            see.velocity(),
        )
        order = places.norm(dim=-1).argsort(1)
        nearest = order[:, :1]
        every = (
            torch.cat([turned(places, -heading), turned(speeds, -heading)], -1)
            .gather(1, order[..., None].expand(-1, -1, 4))
            .flatten(1)
        )
        walks = speeds.norm(dim=-1).gather(1, nearest) > 0
        seen = ((see.which == nearest) & see.hit).any(1, keepdim=True)
        return torch.cat(
            [
                see.nearest.log2(),
                every,
                walks,
                seen,
                *([values(self.networks, torch.cat([official, see.now], 1))] if self.networks else []),
            ],
            1,
        )

    def look(self, play):
        i, record = play["i"], play["queue_len"]
        if i == 0:
            return  # nothing seen yet
        notes = self.notes(play["ra_obs"])
        if i == 1:
            self.beside = notes.new_zeros(record, *notes.shape)
            self.files = {
                name: np.lib.format.open_memmap(
                    f"{self.out}_{name}.npy", "w+", kind, (((self.last - record) // CHUNK) * CHUNK, len(notes), size)
                )
                for name, (kind, size) in self.names.items()
            }
        self.beside[(i - 1) % record] = notes  # belongs to the last row of the official record
        if i > record and (i - record) % CHUNK == 0:
            rows, after = slice(record - SETTLED - CHUNK, record - SETTLED), slice(
                record - SETTLED - CHUNK + 1, record - SETTLED + 1
            )
            beside = self.beside[(i + torch.arange(record, device=notes.device)) % record][rows]
            places, two, said = beside.split(
                [self.places, 2, len(self.networks)], -1
            )  # the row after says what the step led to
            parts = {
                "numbers": [
                    play["s_queue"][rows],
                    places,
                    play["l_queue"][rows, :, None],
                    play["g_hs_queue"][after, :, None],
                ],
                "flags": [play["done_queue"][after, :, None], play["g_queue"][after, :, None] > 0, two],
                "values": [said],
            }
            for name, file in self.files.items():
                file[self.written : self.written + CHUNK] = torch.cat(parts[name], -1).cpu().numpy().astype(file.dtype)
            self.written += CHUNK
        if i == self.last:
            assert self.written == len(self.files["flags"])
            [file.flush() for file in self.files.values()]
            open(f"{self.out}.done", "w").close()  # the files above exist from the first step on
            self.end(f"recorded {self.written} steps")


if __name__ == "__main__":
    main(Collect)
