#!/bin/bash
# usage: runtransient.sh <caseName> [nRanks=4] [cpuSet]
#
# Solve a transient case built by mktransient.sh. Mirrors runsolve.sh, including
# the guard that -np must equal the number of processor* dirs from meshing.
#
# cpuSet (e.g. "0-7") confines this job to a fixed set of logical CPUs so that
# several jobs can run concurrently without fighting over cores.
#
# CRITICAL: the confinement is `taskset ... mpirun --bind-to none`.
# Measured: `taskset -c 32-47 mpirun --bind-to core` IGNORES the inherited
# affinity mask and rebinds ranks onto cpus 0-15. That silently put a benchmark
# on top of the production sweep. --bind-to none inherits the mask correctly
# (verified via /proc/self/status).
source /usr/lib/openfoam/openfoam2606/etc/bashrc
A=$HOME/OpenFOAM/run/ahmed
C=$A/cases/$1
NP=${2:-4}
CPUSET=${3:-}
PHYS=$(lscpu -p=CORE 2>/dev/null | grep -vc '^#')
MPIOPT="--bind-to none"
PRE=""
[ -n "$CPUSET" ] && PRE="taskset -c $CPUSET"
cd "$C" || exit 1

NDIR=$(ls -d processor* 2>/dev/null | wc -l)
if [ "$NDIR" -ne "$NP" ]; then
  echo "FAIL $1: mesh decomposed into $NDIR domains but -np $NP requested."; exit 1
fi

# Detect a usable restart checkpoint BEFORE wiping anything. Note that the
# reset glob `0.[0-9]*` matches checkpoint dirs like 0.0999 as well as the 0
# directory, so running it on an interrupted case destroys the restart point.
CKT=$(ls processor0 2>/dev/null | grep -E '^[0-9]+\.?[0-9]*$' | sort -g | tail -1)
RESUME=0
if [ -n "$CKT" ] && [ "$CKT" != "0" ]; then
  RESUME=1
  for d in processor*; do
    for f in U p k omega nut phi; do
      tail -c 400 "$d/$CKT/$f" 2>/dev/null | grep -q '\*\*\*\*\*\*\*' || RESUME=0
    done
  done
fi

if [ "$RESUME" = "1" ]; then
  # Keep 0.orig, the 0 dir and the checkpoint; drop any LATER partial writes,
  # since `startFrom latestTime` would otherwise pick a half-written directory.
  for d in processor*; do
    for t in $(ls "$d" | grep -E '^[0-9]+\.?[0-9]*$' | sort -g); do
      awk -v a="$t" -v b="$CKT" 'BEGIN{exit !(a>b)}' && rm -rf "$d/$t"
    done
  done
  echo "RESUME $1 from t=$CKT -- skipping field reset and potentialFoam"
else
  for d in processor*; do rm -rf "$d"/0 "$d"/[1-9]* "$d"/0.[0-9]*; cp -r 0.orig "$d"/0; done
fi

MEM=$A/logs/$1.solve.mem
$A/memwatch.sh "$MEM" & MW=$!
trap "kill $MW 2>/dev/null" EXIT

T0=$(date +%s)
# potentialFoam gives pimpleFoam a divergence-free start, which matters far more
# for a transient run than a steady one -- a bad initial field takes real
# physical time to wash out and pollutes the averaging window.
# On resume the checkpoint IS the developed field; re-running potentialFoam
# would overwrite it with a fresh potential solution and discard the work.
if [ "$RESUME" = "1" ]; then
  RCP=0
  echo "skipped potentialFoam (resuming from developed field at t=$CKT)"
else
  $PRE mpirun $MPIOPT -np $NP potentialFoam -parallel -writephi > log.potentialFoam 2>&1
  RCP=$?
fi
if [ $RCP -ne 0 ]; then
  # Abort rather than warn. A transient run started from a uniform field spends
  # real physical time washing out an initial transient, which then pollutes the
  # fieldAverage window -- and the run still "succeeds", so the damage is silent.
  echo "FAIL $1: potentialFoam rc=$RCP -- refusing to start pimpleFoam from a bad field"
  grep -a -m1 -A3 "FATAL" log.potentialFoam | head -6
  exit 1
fi
# Keep the pre-resume log; `>` would erase the record of the first segment.
if [ "$RESUME" = "1" ] && [ -f log.pimpleFoam ]; then
  mv log.pimpleFoam "log.pimpleFoam.seg$(date +%s)"
fi
$PRE mpirun $MPIOPT -np $NP pimpleFoam -parallel > log.pimpleFoam 2>&1
RC=$?
T1=$(date +%s)
sleep 1; kill $MW 2>/dev/null

PEAK=$(awk 'NR>1{if($2>m)m=$2}END{printf "%d", m}' "$MEM" 2>/dev/null)
LAST=$(grep -a "^Time = " log.pimpleFoam | tail -1 | awk '{print $3}')
CO=$(grep -a "^Courant Number" log.pimpleFoam | tail -1)
echo "TRANSIENT case=$1 np=$NP rc=$RC wall_s=$((T1-T0)) lastTime=$LAST peakRAM_MB=$PEAK"
echo "  $CO"
