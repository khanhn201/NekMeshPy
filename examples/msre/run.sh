#!/bin/bash
# Rebuild the MSRE conjugate hex mesh (fuel salt + graphite, order 2, channel boundary layer) from the shipped inputs
# (sec/inputs.tar.zst, p1/lattice.pkl, p4/bore_axes.npy, p4/pipe_axis.npy).  Output: stack/msre_r3_cht.{re2,vtu}.
#   ./run.sh                 full chain
#   FROM=bl ./run.sh         start at a stage; TO=stage stops after one
#   stages: inputs fullsec2 tubesnap2 fullmat3 tubes bandcup3 seccheck stage                     (2D section, sec/)
#           build vloft twist ovl links dc top assemble repair reptop bl untwist order2 export checks  (3D, stack/)
# Steps run in a memory-capped systemd scope when available (MEM, default 128G per step); NOCAP=1 skips it.
set -eo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$ROOT/../.." && pwd)
SEC=$ROOT/sec
V=$ROOT/stack
PY=${PY:-python}
MEM=${MEM:-128G}
export PYTHONPATH=$R:$ROOT/p1${PYTHONPATH:+:$PYTHONPATH} MSRE_ROOT=$ROOT OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export ORDER=2 CORE_O=2 CORE_NZ=32
export N_CORE=${N_CORE:-60} U_REF=${U_REF:-2} K_DOME=${K_DOME:-12} DZ_COL=${DZ_COL:-17}
export Z_CAP=${Z_CAP:-2077.0} H_RIM=${H_RIM:-4.0} CUP_D=${CUP_D:-36.0} CUP_DV=${CUP_DV:-3.0}
export PINCH_STRICT=${PINCH_STRICT:-1} BL_PINCH_STRICT=${BL_PINCH_STRICT:-1}
mkdir -p "$ROOT/logs"
go=0; [ -z "$FROM" ] && go=1

cap() {
    if [ -z "$NOCAP" ] && command -v systemd-run >/dev/null && systemd-run --user --scope -q true 2>/dev/null; then
        systemd-run --user --scope -q -p MemoryMax=$MEM "$@"
    else
        "$@"
    fi
}
st() {      # st <name> <dir> <cmd...>
    local n=$1 d=$2; shift 2
    [ "$n" = "$FROM" ] && go=1
    [ $go = 1 ] || return 0
    echo "== $n $(date +%H:%M:%S)"
    (cd "$d" && cap "$@" > "$ROOT/logs/$n.log" 2>&1) || { echo "!! $n failed, see logs/$n.log"; tail -5 "$ROOT/logs/$n.log"; exit 1; }
    { grep -v "Warning\|^ *it " "$ROOT/logs/$n.log" || true; } | tail -3
    [ "$n" != "$TO" ] || exit 0
}

st inputs    $SEC bash -c "zstd -d -q -c inputs.tar.zst | tar xf -"
st fullsec2  $SEC $PY fullsec2.py
st tubesnap2 $SEC $PY tubesnap2.py hi_reg.pkl
st fullmat3  $SEC $PY fullmat3.py
st tubes     $SEC bash -c "cp fullmat3.pkl fullmat3_par.pkl && $PY tubes.py fullsec2.pkl fullmat3.pkl && $PY f0strip.py fullsec2.pkl fullmat3.pkl"
st bandcup3  $SEC $PY bandcup3.py
st seccheck  $SEC bash -c "$PY noisland.py fullsec2.pkl fullmat3.pkl bandcup3.pkl rimnobl.pkl && $PY preflight.py fullsec2.pkl fullmat3.pkl bandcup3.pkl rimnobl.pkl && $PY b3check.py fullsec2.pkl fullmat3.pkl rimnobl.pkl"
st stage     $SEC $PY -c "
import pickle, shutil, numpy as np
F = pickle.load(open('fullsec2.pkl', 'rb')); F['NOBL'] = np.asarray(pickle.load(open('rimnobl.pkl', 'rb'))['NOBL'], bool)
pickle.dump(F, open('fullsec.pkl', 'wb')); shutil.copy('fullmat3.pkl', 'fullmat.pkl'); shutil.copy('bandcup3.pkl', 'bandcup.pkl')"

st build     $V $PY build3d_r3.py
st vloft     $V/l2 env L2_ORDER=1 STOP2D= $PY vloft.py
st twist     $V/l2 env IN=head_L2_vloft.pkl OUT=head_L2_tw TGT=0.02 GROW=2 ROUNDS=40 $PY vskin_twist.py
st ovl       $V/l2 env IN=head_L2_tw.pkl OUT=head_L2_lin HMIN=0 $PY vskin_ovl_fix.py
st links     $V bash -c "cp head_sec.pkl $ROOT/p4/head_sec.pkl && cp p1_section.pkl $ROOT/p1/section.pkl && $PY -c \"
import pickle, numpy as np
from nekmeshpy import HexMesh
from nekmeshpy.tags.tags import Tags
S = pickle.load(open('stack_raw.pkl', 'rb'))
pickle.dump(HexMesh.from_corners(S['P'], S['H'], Tags.from_dense(np.asarray(S['tags']))), open('$ROOT/p1/upper_o2_nz32.pkl', 'wb'))\""
st dc        $ROOT/p4 bash -c "$PY dc3.py && $PY volute.py && cp volute.pkl volute_o2.pkl && $PY inlet2.py"
st top       $ROOT/p5 bash -c "$PY head_top.py && $PY skin.py && $PY pocket.py"
st assemble  $V env L2PKL=$V/l2/head_L2_lin.pkl $PY assemble2.py $ROOT assembled.pkl
st repair    $V $PY repair.py assembled.pkl assembled_i.pkl
st reptop    $V $PY repair_top.py assembled_i.pkl assembled_r.pkl
st bl        $V bash -c "${KEEP_FLIP:+:} rm -f bl_flip.npy; for p in 1 2 3 4; do $PY bl_pillow.py assembled_r.pkl pillowed.pkl | tee bl_pass.log; grep -q BL_RETRY bl_pass.log || break; done"
st untwist   $V bash -c "NPROC=48 $PY untwist.py pillowed.pkl pillowed_ut.pkl && mv pillowed_ut.pkl pillowed.pkl"
st order2    $V env L2DIR=$V/l2 $PY order2v2.py $ROOT pillowed.pkl msre_r3_o2
st export    $V $PY export2.py msre_r3_o2.pkl msre_r3_cht --vtu
st checks    $V bash -c "$PY $ROOT/p4/re2check.py msre_r3_cht.re2; $PY $ROOT/finish/bc_check.py msre_r3_cht.re2; $PY $ROOT/finish/jac_cert.py msre_r3_cht.re2 msre_r3_cht; $PY wallcheck.py assembled_r.pkl msre_r3_o2.pkl"
echo "== done $(date +%H:%M:%S)"
