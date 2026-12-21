"""Tab-end blocks: the regular x-strip block a F2 key tab ends in when the tile past it has no post (new rim cells, the
central block).  Its outline stays the channel block (+-10.16), wider than the tab (+-4.762), so it is its own tag with
its own material per band.  key (template kind, template face) -> {band: 1 fluid / 0 solid}, merged into CENTRE_LABELS
by fullmat3 (table before reg_rule).  Frozen list; nothing reads the CAD at run time."""
TAB_END_FACES = [146, 148, 168, 170, 395, 425, 436, 468, 746, 786, 1051, 1196, 1600, 1797, 2237, 2294, 2346, 2367]
TAB_END = {"F2": 1}
TAB_END_LABELS = {(kind, f): dict(TAB_END) for f in TAB_END_FACES for kind in ("vstrip", "cpil")}
