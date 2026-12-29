"""The alarm of one safety network with the search for the recovery command of another.

NETWORKS, NETWORK and LIMIT choose the alarm, as for ../memory_test/remember.py; SEARCH_NETWORKS,
SEARCH_NETWORK and SEARCH_LIMIT choose the search.
"""

import os

from remember import Remembers, drive  # imports Isaac Gym, which must come before torch
import torch


def driver(name):
    """The networks that learned the chance of a hit are recurrent and need their memory."""
    return Remembers if "chance" in name else drive.Chosen


class Swap(torch.nn.Module):
    def __init__(self, network, name, inputs, limit):
        super().__init__()
        other = os.environ["SEARCH_NETWORK"]
        searcher = torch.load(os.environ["SEARCH_NETWORKS"])[other]
        self.alarm = driver(name)(network, name, inputs, limit)
        self.search = driver(other)(searcher, other, inputs, float(os.environ["SEARCH_LIMIT"]))

    def forward(self, x):
        said = self.search(x)  # asked in every step, so that a memory takes every step in
        if isinstance(self.search, Remembers) and self.search.before is None:
            # the other alarm can call for the search before the official program has looked: empty memory
            self.search.before = self.search.after
        return said if x.requires_grad else self.alarm(x)


if __name__ == "__main__":
    drive.main(Swap)
