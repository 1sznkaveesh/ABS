"""Scoring for recovery_eval.py: how often the robot falls, and how well it follows the commanded speed and turn at
the end of an episode.
"""

import numpy as np


class RecoveryScore:
    def __init__(self, robots, episodes, tail):
        self.quota, self.tail = episodes, tail
        self.counted = np.zeros(robots, int)
        self.falls = np.zeros(robots, int)
        self.recent = [[] for _ in range(robots)]  # (speed, yaw) errors of the current episode
        self.errors = []  # the same of the episodes without a fall

    def update(self, done, timeout, speed_error, yaw_error):
        """One call per step. On the step that ends an episode the robot has already been reset, so its errors are
        not used.
        """
        for i in np.flatnonzero(self.counted < self.quota):
            if not done[i]:
                self.recent[i] = (self.recent[i] + [(speed_error[i], yaw_error[i])])[-self.tail :]
                continue
            self.counted[i] += 1
            if timeout[i]:
                self.errors.append(np.mean(self.recent[i], 0))
            else:
                self.falls[i] += 1
            self.recent[i] = []

    @property
    def finished(self):
        return bool((self.counted >= self.quota).all())

    def result(self):
        n, (speed, yaw) = int(self.counted.sum()), np.mean(self.errors, 0) if self.errors else (float("nan"),) * 2
        return {
            "episodes": n,
            "falls": int(self.falls.sum()),
            "fall_rate": float(self.falls.sum() / n),
            "speed_error": float(speed),
            "yaw_error": float(yaw),
        }
