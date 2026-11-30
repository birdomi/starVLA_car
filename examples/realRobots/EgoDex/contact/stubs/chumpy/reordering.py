import numpy as np
from . import Ch


class Select(Ch):
    @property
    def r(self):
        d = self.__dict__
        return np.asarray(d["a"]).ravel()[np.asarray(d["idxs"])].reshape(d["preferred_shape"])
