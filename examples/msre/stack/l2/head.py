"""Stand-in for examples/msre/p4/head.py: only the lower-head surfaces and radii vloft/vanes/vskin need."""
import os
import numpy as np
R_W = 704.85
R_CAN, R_VES = 711.2, 738.4990768478899
R_MID = 0.5 * (R_CAN + R_VES)
ROWS = [R_W, R_CAN, R_MID, R_VES]
R0V = 459.1
VHW = 6.35
NV = 48


def head_z(r):
    r = np.asarray(r, float)
    z = 1401.56 - np.sqrt(np.maximum(1376.159 ** 2 - (r + 3.03) ** 2, 0))
    z = np.where(r > 652.95, 404.44 - np.sqrt(np.maximum(232.739 ** 2 - (r - 558.34) ** 2, 0)), z)
    z = np.where(r > 708.34, 298.99 - np.sqrt(np.maximum(102.215 ** 2 - (r - 636.28) ** 2, 0)), z)
    return z


def s2_floor(r):
    return np.clip(206.4985 + (np.asarray(r, float) - 386.48) / 2.8637, 206.4985, 298.987)


def s0(r):
    return np.minimum(head_z(r), s2_floor(r) - 6.0)


CUP_D = float(os.environ.get("CUP_D", "36.0"))
CUP_DV = float(os.environ.get("CUP_DV", "3.0"))
CUP_R1, CUP_R2 = float(os.environ.get("CUP_R1", "400.0")), float(os.environ.get("CUP_R2", "459.1"))


def cup_depth(r):
    """depth of the cup layers under the KN floor (build3d_r3): CUP_D in the open plenum inside CUP_R1, where the
    stack sheds its KN pillows; CUP_DV over the vanes, where they stay pillowed and the layers only pass through."""
    if CUP_D <= 0:
        return np.zeros(np.shape(r))
    t = np.clip((np.asarray(r, float) - CUP_R1) / (CUP_R2 - CUP_R1), 0.0, 1.0)
    return CUP_D * (1 - t) + CUP_DV * t


def s1(r):
    r = np.asarray(r, float)
    tau = (216.88 - head_z(R0V)) / (s2(R0V) - head_z(R0V))
    inner = s0(r) + tau * (s2(r) - s0(r))
    vt = np.minimum(216.88 + 0.2549 * (r - R0V), 277.94)
    z = np.where(r >= R0V, vt, inner)
    return np.clip(z, s0(r) + 1.5, s2(r) - 4.5)


def s2(r):
    return s2_floor(r) - cup_depth(r)
