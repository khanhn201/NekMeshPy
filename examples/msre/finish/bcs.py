"""Nek BC tables for the exported models: the fluid-only mesh, and the conjugate one (fluid + graphite)."""
from nekmeshpy.core.boundary_condition import BoundaryConditions

FLUID = {"inlet": ("v  ", 1), "outlet": ("O  ", 2), "wall": ("W  ", 3), "channel": ("W  ", 4)}
CHT = BoundaryConditions(
    velocity={"inlet": ("v  ", 1), "outlet": ("O  ", 2), "wall": ("W  ", 3), "channel": ("W  ", 4), "interface": ("W  ", 5)},
    temperature={"inlet": ("t  ", 1), "outlet": ("O  ", 2), "wall": ("I  ", 3), "graphite_bottom": ("I  ", 4)})


def is_cht(mesh):
    return "solid" in set(mesh.element_tags.unique()) if len(mesh.element_tags) else False


def export(mesh, name, vtu=False):
    """.re2 (+ .vtu) with the table that fits the mesh: CHT (fluid listed first) when it has a solid region."""
    from nekmeshpy.io.writer import to_re2, to_vtu
    bc = CHT if is_cht(mesh) else FLUID
    to_re2(mesh, name + ".re2", bc=bc, **({"fluid": "fluid"} if is_cht(mesh) else {}))
    if vtu:
        to_vtu(mesh, name + ".vtu", bc=bc)
