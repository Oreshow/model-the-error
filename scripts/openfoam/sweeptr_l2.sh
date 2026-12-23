#!/bin/bash
# sweeptr_l2.sh -- transient (URANS k-omega SST) yaw sweep on the L2 mesh,
# running several angles CONCURRENTLY at few ranks each.
#
# CONCURRENCY: MEASURED AND REJECTED FOR THIS WORKLOAD
# The plan was 6 concurrent jobs x 4 ranks, on the strength of logs/matrix.out
# (L3 mesh, steady simpleFoam, 60 iterations):
#     1 job  x 4 ranks   43.1 min/angle
#     4 jobs x 4 ranks   42.1 min/angle   <- looked like 4x throughput for free
#
# That does NOT transfer to transient L2. Measured directly, same mesh, same
# physical time t=0.0825 s:
#     solo,       16 ranks    62 s
#     6 concurrent, 4 ranks  665 s        <- 10.7x SLOWER per job
# Six jobs at 10.7x each is ~1.8x WORSE throughput than running them one at a
# time on 16 ranks. The old benchmark does not carry over because it measured
# STEADY simpleFoam on a different mesh; pimpleFoam does several outer
# correctors and a full GAMG pressure solve per timestep, so it is far more
# sensitive to having only 4 ranks.
#
# LESSON: re-measure scaling for the actual solver and mesh. A benchmark from a
# different solver on a different mesh is not evidence.
#
# Default is therefore NJOB=1, NR=16 (sequential). ~20 min/angle, measured.
#
# TIMING BASIS (measured, TR_L2_psi0): 0.694 s/step, 1201 s wall for endTime=1.0
# => ~20 min/angle at 16 ranks. At 4 ranks/job expect longer per job, but 6 jobs
# run at once, so the wall time for 7 angles should be ~2 waves.
#
# avgStart=0.7 is MEASURED, not assumed. TR_L2_psi0 showed a monotonic
# exponential approach with tau=0.144 s and NO shedding tone (detrended
# residual std 0.00082 vs raw 0.01817). At t>=0.7 the running mean of Cd is
# stable to 0.34%. Averaging from 0.3 would fold the decaying transient into
# the mean and bias Cd low by ~4%.
#
# Not run under `set -e`: OpenFOAM's bashrc returns non-zero.
source /usr/lib/openfoam/openfoam2606/etc/bashrc
A=$HOME/OpenFOAM/run/ahmed

ET=${ET:-1.0}
AS=${AS:-0.7}
DT=${DT:-1e-4}
MAXCO=${MAXCO:-5}
NR=${NR:-16}                # ranks per job  (16 measured fastest for pimpleFoam L2)
NJOB=${NJOB:-1}             # concurrent jobs (concurrency measured harmful; see above)
BASE=${BASE:-mesh_L2}
ANGLES=${ANGLES:-"0 2.5 5 7.5 10 12.5 15"}
MAN=$A/logs/tr_l2_manifest.csv
LOG=$A/logs/sweeptr_l2.log

mkdir -p "$A/logs"
[ -f "$MAN" ] || echo "fidelity,yaw_deg,case,cells,endTime,avgStart,deltaT,maxCo,ranks,wall_s,Cd,Cl,Cs,CmYaw,surface_pts,status" > "$MAN"

say() { echo "$@" | tee -a "$LOG"; }

say "=== transient L2 sweep  $(date -Is) ==="
say "    endTime=$ET avgStart=$AS maxCo=$MAXCO  base=$BASE"
say "    $NJOB concurrent jobs x $NR ranks = $((NJOB*NR)) ranks of 24 physical cores"

# ---- build every case first, so a build error cannot half-launch a wave -----
PENDING=""
for y in $ANGLES; do
  TAG=$(echo "$y" | tr -d '.')
  NAME="TRL2_psi${TAG}"
  if grep -q ",$NAME," "$MAN" 2>/dev/null; then say "[skip] $NAME already recorded"; continue; fi
  "$A/mktransient.sh" "$BASE" "$NAME" "$y" "$ET" "$AS" "$DT" "$MAXCO" "$NR" >>"$LOG" 2>&1 || {
    say "FAIL mktransient $NAME"; continue; }
  PENDING="$PENDING $NAME:$y"
done
say "    built:$(echo $PENDING | tr ' ' '\n' | wc -l) cases"

# ---- run in waves of NJOB, each job pinned to its own disjoint cpuset -------
# taskset + `mpirun --bind-to none` is REQUIRED: --bind-to core ignores the
# inherited affinity mask and rebinds every job onto cpus 0-N, silently stacking
# them on the same cores (documented in runtransient.sh).
WAVE=0
set -- $PENDING
while [ $# -gt 0 ]; do
  WAVE=$((WAVE+1))
  say ""
  say "--- wave $WAVE  $(date '+%H:%M:%S') ---"
  PIDS=""; NAMES=""
  SLOT=0
  while [ $# -gt 0 ] && [ $SLOT -lt $NJOB ]; do
    ENTRY=$1; shift
    NAME=${ENTRY%%:*}; Y=${ENTRY##*:}
    LO=$((SLOT*NR)); HI=$((LO+NR-1))
    say "    launch $NAME (yaw=$Y) on cpus $LO-$HI"
    "$A/runtransient.sh" "$NAME" "$NR" "$LO-$HI" > "$A/logs/$NAME.out" 2>&1 &
    PIDS="$PIDS $!"; NAMES="$NAMES $NAME"
    SLOT=$((SLOT+1))
  done
  say "    waiting on $SLOT jobs..."
  for p in $PIDS; do wait "$p"; done
  say "    wave $WAVE done $(date '+%H:%M:%S')"
  for NAME in $NAMES; do
    say "      $(tail -2 "$A/logs/$NAME.out" | tr '\n' ' ')"
  done
done

say ""
say "=== all waves complete $(date -Is); validating ==="
"$A/validatetr.sh" "$ANGLES" "$ET" "$AS" "$DT" "$MAXCO" "$NR" 2>&1 | tee -a "$LOG"
