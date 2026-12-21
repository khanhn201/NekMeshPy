"""Stand-in for examples/msre/p4/head3d.py: the new lower-head section (l2sec.pkl from build3d.py)."""
import os, pickle
import numpy as np
from q2d import Sec
HERE = os.path.dirname(os.path.abspath(__file__))
_D = pickle.load(open(os.path.join(HERE, "l2sec.pkl"), "rb"))
HS = dict(quads=[(tuple(int(v) for v in q), l, None) for q, l in zip(_D["Q"], _D["lab"])],
          keys={i: i for i in range(len(_D["X"]))}, X_kn=np.asarray(_D["X"], float))
HQ = np.asarray(_D["Q"]); HLAB = list(_D["lab"])


def section(X, quads=None, labs=None):
    S = Sec()
    S.X = [tuple(p) for p in X]
    S.quads = [list(q) for q in (HQ if quads is None else quads)]
    S.lab = list(HLAB if labs is None else labs)
    return S
