"""Label table for the regular template faces next to the central block that reg_rule (written for non-central tiles) gets
wrong: the central cell's bounding channel strips / corner junctions and the stadium slots beside the block.
key (template kind, template face) -> {band: 1 fluid / 0 solid}; fullmat applies it after reg_rule.  Filled once from the
band sections (labcheck.py) and frozen here; nothing reads the CAD at run time."""
CENTRE_LABELS = {
    ('cpil', 1600): {'C': 1, 'D': 1, 'E': 1},
    ('cpil', 1629): {'B': 1},
    ('cpil', 1714): {'C': 1, 'D': 1, 'E': 1},
    ('cpil', 1741): {'B': 1},
    ('cpil', 1769): {'B': 1},
    ('cpil', 1771): {'B': 1},
    ('cpil', 1795): {'C': 1, 'D': 1, 'E': 1},
    ('cpil', 1797): {'C': 1, 'D': 1, 'E': 1},
    ('junc', 1713): {'A': 0, 'B': 0, 'C': 0, 'D': 0},
    ('junc', 1715): {'A': 0, 'B': 0, 'C': 0, 'D': 0},
    ('junc', 1742): {'A': 0, 'B': 0, 'C': 0, 'D': 0},
    ('junc', 1821): {'A': 0, 'B': 0, 'C': 0, 'D': 0},
    ('vstrip', 1600): {'E': 1},
    ('vstrip', 1714): {'A': 0, 'B': 0, 'C': 1, 'D': 1, 'E': 1},
    ('vstrip', 1741): {'A': 0, 'B': 1, 'C': 0, 'D': 0},
    ('vstrip', 1769): {'A': 0, 'B': 1, 'C': 0, 'D': 0},
    ('vstrip', 1795): {'A': 0, 'B': 0, 'C': 1, 'D': 1, 'E': 1},
    ('vstrip', 1797): {'E': 1},
}
