"""Stand-in for chumpy, only to unpickle the MANO .pkl files (chumpy itself no longer imports with current numpy)."""
import numpy as np


class Ch:
    def __setstate__(self, state):
        self.__dict__.update(state if isinstance(state, dict) else {})

    @property
    def r(self):
        return np.asarray(self.__dict__["x"])

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.r, dtype=dtype)

    shape = property(lambda self: self.r.shape)

    def __getitem__(self, item):
        return self.r[item]

    def __len__(self):
        return len(self.r)
