"""usage: export_bl.py mesh.pkl OUT [--vtu] -> OUT.re2 (corners + 'm' edge midpoints) [and OUT.vtu];
the conjugate table (finish/bcs.py) when the mesh has a solid region."""
import os, sys, pickle
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "finish"))
import bcs
m = pickle.load(open(sys.argv[1], "rb"))
bcs.export(m, sys.argv[2], vtu="--vtu" in sys.argv)
