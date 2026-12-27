# SPDX-License-Identifier: Apache-2.0
import secrets
from functools import cache


class Generator:
    def __init__(self, device="cpu"):
        self.device = device
        self.seed()

    def seed(self):
        self.manual_seed(secrets.randbits(64))
        return self._seed

    def manual_seed(self, seed):
        self._seed, self._offset = int(seed) & ((1 << 64) - 1), 0
        return self

    def initial_seed(self):
        return self._seed

    def get_offset(self):
        return self._offset

    def set_offset(self, value):
        self._offset = int(value)

    def get_state(self):
        return self._seed, self._offset

    def set_state(self, state):
        self._seed, self._offset = state
        return self


@cache
def generator(device):
    return Generator(device)


def get_rng_state():
    return generator('cpu').get_state()


def set_rng_state(state):
    generator('cpu').set_state(state)
