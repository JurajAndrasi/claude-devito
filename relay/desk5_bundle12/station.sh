#!/bin/bash
# station.sh STA T OUTDIR [RUNS]     (H10) one station: all runs, both bands, one build per band, merged traces.
# e.g.  CODE=../ooc/FULL_MPI_v27stage1ybdep.py DRV=dgrid_run_station.py bash station.sh 12 120 out/S12 fx,fy,fz,rx,ry,rz
# T = length of the merged traces [s]. Rerun: a band whose last results npz exists is skipped.
set -eu
STA=$1; T=$2; OUT=$3; RUNS=${4:-fx,fy,fz,rx,ry,rz}
: "${CODE:?main code}" "${DRV:?driver with the builders yw, mr, out}"
CASE=${CASE:-RECIP}; BLK=${BLK:-iim_recip_so8z.json}; T_HIGH=${T_HIGH:-35}; T0=1.02; HERE=$(cd "$(dirname "$0")" && pwd)
add() { python3 -c "print(f'{$1 + $2:.2f}')"; }
export FD_STA=$STA FD_RUNS=$RUNS FD_FMAX=20 FD_RUN_NPZ=1 FD_FINE_XCONTIG=1 FD_PSI_FP16=1 FD_SO_XY=8 FD_FS=sym8 FD_SO_Z=8 \
       FD_SO_Z_BLOCKS=$BLK FD_PT8=1 FD_ROT_ORDER=8 FD_YWIN=1
mkdir -p "$OUT"
band() {                              # name T z_I z_uniform further switches
  local b=$1 t=$2 zi=$3 zu=$4; shift 4
  if ls "$OUT/$b"/*_"${RUNS##*,}"_results.npz > /dev/null 2>&1; then echo "$b: done, skipped"; return; fi
  env FD_BAND="$b" FD_BENCH_TEND="$t" FD_DG_ZST="{\"z_uniform\":$zu,\"r_max\":3,\"growth\":0.16}" "$@" \
      python3 "$DRV" "$CODE" "$CASE" "$zi" 3 auto "$OUT/$b" > "$OUT/$b.log" 2>&1 || { echo "$b FAILED, see $OUT/$b.log"; exit 1; }
}
SECONDS=0
band high "$(add "$T_HIGH" $T0)" 109.401 30 FD_H=2.5 FD_DEPTH=500 FD_Q_CB2=1 FD_Q_FIT=3,45; echo "high band: $SECONDS s"
band low  "$(add "$T" $T0)"      218.802 60 FD_H=5;                                          echo "both bands: $SECONDS s"
for r in ${RUNS//,/ }; do
  python3 "$HERE/band_merge.py" "$OUT"/low/*_"${r}"_results.npz "$OUT"/high/*_"${r}"_results.npz "$OUT/S${STA}_$r.npz"
done
