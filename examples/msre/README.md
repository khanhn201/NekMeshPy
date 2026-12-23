# msre: conformal conjugate hex mesh of the MSRE core

`./run.sh` rebuilds the reference mesh: a conformal, order-2, conjugate (fuel salt + graphite) hex mesh of the Molten
Salt Reactor Experiment (MSRE) core, `core_fluid_cleanup_v5.STEP` (one OCC solid, 14,113 faces, mm, axis = z,
z 25.4 to 2708), with one boundary-layer cell on every fuel-channel wall. The STEP is not shipped.

Output: `stack/msre_r3_cht.re2` (Nek5000 / nekRS, conjugate: fluid listed first, a velocity and a temperature
boundary block, one `'m'` curve record per curved edge) and `stack/msre_r3_cht.vtu`.

This is a multi-script pipeline, not a flat example. `tests/test_examples.py` runs only the top-level
`examples/*.py`, so it does not run this. It was developed in `scratch/kirk/v2` (`rim3h` for the 2D section, `r3`
for the 3D stack) and copied here unchanged apart from paths. The pipeline does no gmsh meshing; the one gmsh mesh
is in a shipped input, the rim section (see *Inputs*).

## Reference run (run 29, 2026-12-23)

| | |
|---|---|
| hexes | 8,438,962 (fluid 5,504,818 = `nelgv`, graphite 2,934,144) |
| order | 2; 6,028,240 curved edges in the `.re2` |
| connectivity | one component, watertight, conformal, no face shared by more than 2 hexes |
| validity | 0 inverted, 0 twisted faces, **0 overlapping pairs** (exact trilinear test, 1560 s) |
| corner map (what `.re2` stores) | min scaled Jacobian 5.97e-5; det J > 0 proved at every GLL level N=1..7 for all but 1 hex, and that one is positive on a 24^3 lattice |
| curved map (what Nek builds from the `'m'` midpoints) | 0 inverted; det J > 0 proved for every hex |
| walls | every fluid/graphite wall node within 0.0075 mm of its wall as built (`wallcheck.py`; 859 slid along it, by at most 1.43 mm) |
| `.re2` | passes parRSB's `parCon` checks for `connectivityTol` below 0.388 (default 0.2) |
| boundary rows | velocity 1,414,884, temperature 291,246; 0 leaks, 0 rows on interior faces, 0 duplicate rows, 0 coincident wall pairs |

Run on a 72-core machine: the 2D section took 56 min (`bandcup3` 40 min), the 3D chain 3.0 h (build 24 min, lower
head 14 min, old parts 7 min, assemble 6 min, repair 37 min, BL 21 min, untwist 4 min, order 2 20 min, export 3 min,
checks 47 min including the overlap report). Run 29 restarted at `bl` from run 28's checkpoint (the same section and
stack up to `assembled_r.pkl`); the stages before it are run 28's.

**Solver smoke test (run 19, not repeated for run 29).** nekRS v26, polynomial order 5, 468 ranks (39 Aurora
nodes), `dt` 5e-6, 100 steps of the conjugate case: exit 0 after 341 s, CFL 0.093 to 0.101, pressure iterations
370 at step 1 and about 27 by step 50.

## Running

```bash
./run.sh                    # full chain; the 2D section needs ~16 GB, the 3D stack up to ~100 GB
FROM=build ./run.sh         # restart at a stage (the section pickles must exist)
TO=stage ./run.sh           # stop after a stage (here: the 2D section only)
PY=/path/to/python ./run.sh
NOCAP=1 ./run.sh            # no systemd memory scope (e.g. on a server without user systemd)
```

Each stage runs inside `systemd-run --user --scope -p MemoryMax=$MEM` (default `128G`) when user systemd is
available, and writes `logs/<stage>.log`. Stages:

- 2D section, in `sec/`: `inputs fullsec2 tubesnap2 fullmat3 tubes bandcup3 seccheck stage`.
- 3D stack, in `stack/` (with the old parts in `p4/` and `p5/`): `build vloft twist ovl links dc top assemble repair
  reptop bl untwist order2 export checks`.

`PINCH_STRICT=1` and `BL_PINCH_STRICT=1` are the defaults: the stack and the boundary layer **stop** instead of
changing a material when the section's materials would leave a pinch. A pinch is fixed in the section (labels,
tables), never after the fact.

## Inputs

- `sec/inputs.tar.zst` (8 MB, unpacked by the `inputs` stage) holds the 2D section as it stood when run 28 started:
  - the regular tiling's per-level positions (`rimmesh_s.pkl`, `sectlev_<0..14>.npz`, `rimkeys.pkl`, `topo6.pkl`,
    `real.pkl`, `tabf2.pkl`);
  - the central 5x5 block (`cenmesh.pkl`, `cenlev.pkl`, `cenmerge.pkl`, `cenarr6.pkl`, `cenwalls.pkl`);
  - the new rim (`rimmesh2.pkl`, `rimlev.pkl`, `rimwalls.pkl`, `rimnobl.pkl`) and its material table
    (`rimmat_new.pkl`, read by `fullmat3`);
  - the tube regions (`tubereg.pkl`);
  - `band_thick.pkl`: band thickness per quad, from an earlier stack, read by `bandcup3` and `preflight` to keep cups
    out of thin bands;
  - `hi_reg.pkl`: the `hi` band's material (= `REG["hi"]` of `fullmat3.pkl` after `tubes`).

  `tubesnap2` holds the `hi` walls vertical. It reads `hi_reg.pkl` because it runs before `fullmat3`. The mask is a
  fixed point: rerunning gives the same `REG["hi"]`.

  These were made from CAD sections of the STEP (`comp/cadsect_<z>.pkl`, a `gmsh` read of planar cuts, not shipped)
  by the scratch scripts in `scratch/kirk/v2/rim3h`; the rim by `scratch/kirk/v2/rimcleanG`; the stringer apex
  O-grids by `scratch/apex5/apex_ogrid2.py` (`APEX_RAD=0,0.5,1`, seams at 45°, both O-grid multipliers 0.8). Regenerating them is
  not part of `run.sh`.
  - The rim's topology comes from an ILP over the CAD rim faces. Each face is then refilled with gmsh quads on its
    own boundary nodes, so the faces meet conformally. This is the pipeline's only gmsh mesh.
- `p1/lattice.pkl`: the per-cell classification of the 50.8 mm graphite lattice (full or cut cell, bays).
- `p4/bore_axes.npy`, `p4/pipe_axis.npy`: the 84 inlet-bore axes and the inlet-pipe axis, measured from the STEP
  with `cad/fit_bores.py` and `cad/fit_pipe.py` (see *Re-measuring the CAD*).

## Pipeline

### 2D section (`sec/`)

One quad section of the whole core, with node positions at 15 levels: the 14 band levels of the bottom lattice zone
(KN up to A) plus level 14, the stringer tops. Every 3D band is lofted between two levels of this one section, so the
stack is conformal by construction. Three regions, joined at shared nodes on their boundaries
(`own` 0 / 1 / 2):

- **regular tiling** (`own` 0): one template per 50.8 mm stringer cell. Stringer: square, ring, circle, pillow ring,
  and at the apex a 4-quadrant O-grid (the coarsest `quadrant_ogrid` core, 16 quads, plus two radial layers of 16)
  with its seams on the diagonals, so the four pyramid ridges are mesh edges. The outer radial layer is the pin pillow
  ring; the inner one belongs to the core. Joint: a 4-row strip with the fuel-channel stadium. Junction: a 16-node square. Each level puts the
  template nodes on that band's real features (pins, slots, plates, posts).
- **central 5x5 block** (`own` 1): its own arrangement mesh (thimbles, central posts), positioned per level from the
  CAD curve families.
- **new rim** (`own` 2): homogeneous, no boundary layer (`rimnobl.pkl`). It is not required to follow the CAD's rim
  details. Every rim quad takes its material per band from `rimmat_new.pkl`.

Stages:

- `fullsec2.py`: splices the three regions into one section (`fullsec2.pkl`, 81,360 quads: regular 73,184, centre 2,701, rim 5,475), every level checked
  (0 inverted, min scaled Jacobian 0.061, in the rim).
- `tubesnap2.py hi_reg.pkl`: level-14 tube outlines onto their circles, with the tube disk taken from the level-0
  flood fill. The nodes on the `hi` band's material walls are held at their level-0 xy, so those walls rise
  vertically through `hi` instead of leaning into the level-14 smoothing.
- `fullmat3.py`: fluid / solid per quad per band (13 bands plus `core_lo`, `core`, `hi`, `U1a`, `U1b`, `U2`).
  - **Materials are decided from labels and topology, never from the CAD.** A material region is a set of quads
    connected across edges that are not feature lines in that band. Regular tiles follow the lattice rules by
    template label. The rim and gap regions take theirs across non-real arrangement curves. The centre takes one per
    face.
  - Where the rules don't fit, a **lookup table** decides, keyed by `(template kind, template face) -> {band:
    material}`:
    - `centre_labels.py`: regular faces next to the central block.
    - `tab_end_labels.py`: the 18 x-strip blocks a F2 key tab ends in where the next tile has no post (16 rim, 2
      centre). These are fluid in F2.
  - T-joins of walls are closed by an ILP, so the walls are simple curves and pinch-free by construction.
- `tubes.py`: the tube disks are not meshed in core / hi / U1a / U1b / U2, and the graphite opening is fluid in
  `core_lo`. `f0strip.py`: the F0 octagon flats coincide with the H plate edge, so F0 channel fluid would touch H fluid
  along an edge. One cell row of F0 next to each such flat becomes solid.
- `bandcup3.py`: every pillow loop of the section, labelled with the bands it is pillowed in (channel pillows, pin
  pillows, junction pillows). The stack collapses a loop (a "cup") in the layer where an adjacent band stops being
  labelled. Loops pillowed in `hi` are also pillowed in `U1a`, so they collapse on the flat Z_POST plane, not on the
  sloped pyramid surface.
  - Where the apex O-grid's ring (the pin pillow ring) and the stringer ring collapse, the core scales uniformly about
    the disc centre to the stringer square's inscribed radius (`polar_fill`), so it keeps its octagon and the ridges
    stay on its diagonal seams. Only the core's outer layer takes the circle-to-square change. Mapping the core onto the
    square instead puts each quadrant's hub on the square's side (a 180° corner with one radial layer, min scaled
    Jacobian 0.18 with two).
  - Unpillowing never moves a rim node, and moves a tiling | rim interface node by at most `IF_DMAX` (5 mm). The
    rest of the patch is re-smoothed around it.
- `seccheck`, in seconds rather than hours:
  - `noisland.py`: one fluid and one solid region; isolated solid pieces become fluid, sealed fluid pockets solid.
  - `preflight.py`: material pinches per band and across band planes, cups in thin bands, inverted quads.
  - `b3check.py`: build3d's own three pinch tests on these materials.
- `stage`: `fullsec.pkl` (`fullsec2.pkl` plus the `NOBL` rim mask), `fullmat.pkl`, `bandcup.pkl`, the names
  `stack/build3d_r3.py` reads. **`NOBL` must be in `fullsec.pkl`:** without it build3d's pinch gate counts the no-BL
  rim contacts as pinches and stops.

### 3D stack (`stack/`, `p4/`, `p5/`)

| region | z (mm) | made by |
|---|---|---|
| top head: dome, outlet pipe, side branch | 2077 to 2708 | `p5/head_top.py`, `p5/skin.py` |
| side region under the dome rim | 1947.7 to 2077 | `p5/pocket.py` |
| stringer tops: `hi`, `U1a`, `U1b`, `U2`, `U3c` | 1916.24 to 2077 | `stack/build3d_r3.py` |
| core channels (`core`, `core_lo`) | to 1916.24 | `stack/build3d_r3.py` |
| bottom lattice bands A..KN | about 206 to 411 | `stack/build3d_r3.py` |
| lower head with 48 anti-swirl vanes | 25.4 to about 299 | `stack/l2/vloft.py`, `vskin_twist.py`, `vskin_ovl_fix.py` |
| downcomer, 84 tilted inlet bores | 299 to 1889 | `p4/dc3.py`, `p4/tilt.py` |
| inlet volute, tangential inlet pipe | 1682 to 1886 | `p4/volute.py`, `p4/inlet2.py` |

- `build3d_r3.py`: the section as one hex stack, fluid and solid, bottom-up from the KN surface.
  - Band planes: core|hi at 1916.24; hi|U1a on the sloped pyramid surface (Z_PYR 1986.09, apex +H); U1a|U1b at
    Z_POST 2014.48; U1b|U2 at Z_PYR_TALL 2036.89; Z_TOP 2070.
  - z spacing: `N_CORE=60` core layers; `U_REF=2` for the stringer-top zones.
  - **Plenum cups (`L2c`):** the loops pillowed in KN are shed in cup layers under the KN floor, one layer per loop
    stage, `CUP_D` (36 mm) deep in the open plenum inside r = 400 mm. Over the vanes the depth is `CUP_DV` (3 mm); there
    the loops stay pillowed into the lower head. In run 28, 608 loops were shed and 1284 stayed pillowed.
  - **Top cups (`U3c`):** the stack runs on to `Z_CAP` (2077) above Z_TOP. The U2 pillows are shed there, one cup per
    stage, so the top head starts on an unpillowed cap.
  - A plane is pillowed when a band on either side of it is labelled in `bandcup.pkl`. The cup goes in the layer
    whose two planes differ. When a cup collapse spreads, a spread that would move a wall node of the pillowed band is
    refused (612 refusals in run 28).
  - **`RIM_FLAT`:** the stringers the new rim cuts have no apex node or ridge edges there. They get a flat top at
    the pyramid base instead of a lopsided pyramid.
  - Also writes the lower-head section (`l2sec.pkl`, `head_sec.pkl`) and the `Z_CAP` cap section (`p1_section.pkl`).
- `l2/`: the lower head and its vanes, lofted as a skin onto the vane surfaces, with a twist-aware untangle and an
  exact-test overlap repair. These are copies of the `p4` lower-head scripts adapted to the new section.
- `links` (in `run.sh`): hands the stack's interface sections to the old parts.
  - `p4/dc3.py`, `volute.py`, `inlet2.py`: the downcomer with the 84 bores tilted 30.6° (walls on the CAD cylinders
    to 1e-12), and the volute and inlet pipe.
  - `p5/head_top.py`, `skin.py`, `pocket.py`: the top head and side region. They are rebuilt on these interfaces, so
    every weld is conformal.
- `assemble2.py`: merges everything (linear) and names every face. Then:
  - `repair.py`: interior-node repair of folded hexes with the toolkit hex optimizer.
  - `repair_top.py`: top-head skin hexes at the dome flat / outlet pipe corner (none were left in run 28).
- `bl_pillow.py`: the boundary layer. One pillow of hexes on the fluid side of every fluid/graphite face, 0.762 mm
  thick, at most 30% of the shortest fluid edge.
  - Groups end at every band plane where the walls above and below face apart: core | core_lo | A | B | C..D | E |
    F3..F0 | H..lower head and downcomer.
  - The no-BL rim and the outer walls get no layer.
  - Copies are shrunk where they would fold a cell, then checked on a 12^3 lattice per layer hex.
  - The cells still inverted are repaired by the toolkit optimizer on a patch around them. A wall node in the patch
    slides on its wall (the patch's wall faces as a triangle surface); a node where walls meet at more than
    `WALL_DEG` (30°) is frozen. The run stops if a moved wall node ends up more than `WALL_TOL` (0.01 mm) off it.
- `untwist.py`: a cell with a twisted face is invalid. Its interior nodes, plus a ring if needed, are moved to maximise
  the worst of twist margin and scaled Jacobian. Boundary and fluid/graphite wall nodes never move.
- `order2v2.py`: order 2.
  - Edge midpoints of the old order-2 parts are taken exactly (matched by corners).
  - Stack edges on circles take the arc point: pins, posts, tubes, rim rings, channel stadium caps.
  - Lower-head edges are projected onto the vane / shell / vessel surfaces.
  - A cell that curving would push below the floor is straightened.
- `export2.py`: the conjugate `.re2` and the `.vtu`.
- `checks`:
  - `p4/re2check.py`: parRSB's checks on the written file.
  - `finish/bc_check.py`: each boundary block over its own elements.
  - `finish/jac_cert.py`: proves det J > 0 at every GLL level N=1..7 with a Bernstein bound, on the corner map and on
    the curved map Nek builds from the `'m'` midpoints. It also runs `hexmesh.report`'s topology and exact overlap
    checks.
  - `stack/wallcheck.py`: every fluid/graphite wall node of `assembled_r.pkl` (the stack before the boundary layer)
    must lie on its wall in the final mesh, measured against the bilinear wall faces as they were. It fails above
    `WALL_TOL` (0.01 mm).

### Faces and boundary conditions

| name | faces | velocity (fluid elements) | temperature (all elements) |
|---|---|---|---|
| inlet | 260 | `v  ` 1 | `t  ` 1 |
| outlet | 96 | `O  ` 2 | `O  ` 2 |
| wall | 227,174 | `W  ` 3 | `I  ` 3 |
| channel | 820,832 | `W  ` 4 | conformal (`E  `) |
| interface | 366,522 | `W  ` 5 | conformal (`E  `) |
| solid_wall | 63,716 | -- | `I  ` 4 |

- `channel` is the fluid/graphite interface on a fuel-channel wall. `interface` is every other fluid/graphite face:
  pyramid and post tops, rim, bore rings.
- `solid_wall` is graphite on the domain boundary.
- The `.re2` lists the fluid first (`nelgv`), so a nekRS case maps `boundaryIDMapFluid 1,2,3,4,5` and
  `boundaryIDMap 1,2,3,4`.

## Decisions and accepted compromises

- **New rim:** homogeneous and no-BL. It does not reproduce the CAD's near-rim channels.
- **Rim stringer tops:** flat (`RIM_FLAT`), not pyramids.
- **Two radial layers in the apex O-grid:** one more than the coarsest, so the pin pillow ring can collapse at the
  pyramid tops without moving the core's hub onto the stringer square. The stack is 5.95M hexes (run 27, ring never
  collapsed: 5.76M; run 24, 8-spoke apex: 4.68M).
- **F2 tab ends:** fluid, decided by `tab_end_labels.py`, not by a geometric rule.
- **F0 neck at (0, ±25):** fully fluid in the CAD. `f0strip` makes its middle 4 quads solid, because there the F0
  flats coincide with the H plate edge, which would be an edge pinch.
- **No CAD conformance check:** the CAD itself is not clean, so geometry is reviewed on slice plots rather than
  compared automatically.
- **Inherited from the old parts:**
  - Vanes are 12.7 mm slabs with rounded tops and ends.
  - The inlet window's tangential tips are clipped.
  - The can top sits at the core level 2014.48 (CAD 2016.25).
  - The top-head thimbles use the core radii.

## Reproducibility and traps

- Floating-point results differ slightly between machines, and the iterative smoothers amplify that. The fragile
  steps are therefore guarded rather than trusted: untangles, the overlap repair, BL shrinking and `untwist` all
  re-check what they produce.
- The 2D chain was rerun on another machine from the shipped inputs (`TO=stage`). It reproduced run 19's section (from run 19's inputs):
  identical quads, materials and all 3528 pillow loops, with node positions within 0.3 µm (the re-smoothed level 14).
  The pickles are not byte-identical: set ordering and last-digit floats differ.
- An xz cut exactly on a node row (for example y = 63.5) draws false gaps and false asymmetry; cut off the row.
  Likewise slice at y = 0.01, not y = 0.
- The top head's column outline (`head_top.column_mask`) must have no concave corner: `skin.py` maps the outline onto
  the outlet pipe, and a dome quad with 3 corners on it then gets a corner past 180°, one inverted skin hex each.
  The mask's cleanup fills them. Capping how far it grows brings them back (32 inverted in a test run).
- **Validity checks say nothing about where the walls are.** Runs 27 and 28 passed every check above except
  `wallcheck` (added after them) with 1796 wall nodes up to 20 mm off their walls, near the rim (r 620 to 693,
  z 1850 to 2000, and a few at z 410). The BL repair let wall nodes move freely, and `untwist` held only the domain
  boundary. The channel fluid bulged into the graphite, visible as kite-shaped channels in an xy cut. Anything that
  moves nodes must keep them on their walls, and `wallcheck` must pass.
- `run.sh` writes the stack's interface sections into `p1/`, `p4/` and `p5/` (gitignored). A rerun from `dc`
  onward uses whatever `links` last wrote.

## Re-measuring the CAD (optional; needs the STEP and gmsh)

```bash
cd cad
MSRE_STEP=/path/core_fluid_cleanup_v5.STEP python analyze.py    # -> cad/faces.pkl, curves.pkl
MSRE_STEP=/path/core_fluid_cleanup_v5.STEP python fit_bores.py  # -> p4/bore_axes.npy
MSRE_STEP=/path/core_fluid_cleanup_v5.STEP python fit_pipe.py   # -> p4/pipe_axis.npy
```

gmsh only *reads* the STEP here, to measure it.
