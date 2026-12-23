#!/bin/bash
# usage: runsolve.sh <caseName> [nRanks=4]   -- assumes runmesh.sh already ran (mesh in processor*/constant)
source /usr/lib/openfoam/openfoam2606/etc/bashrc
A=$HOME/OpenFOAM/run/ahmed
C=$A/cases/$1
NP=${2:-8}
PHYS=$(lscpu -p=CORE 2>/dev/null | grep -vc '^#')
MPIOPT=""
[ "$NP" -gt "${PHYS:-22}" ] && MPIOPT="--use-hwthread-cpus"
cd "$C"

# guard: the mesh was decomposed by runmesh.sh at some rank count. Solving with a
# different -np silently produces garbage or an obscure failure. Catch it here.
NDIR=$(ls -d processor* 2>/dev/null | wc -l)
if [ "$NDIR" -eq 0 ]; then
  echo "FAIL case=$1: no processor* dirs. Run runmesh.sh first."; exit 1
fi
if [ "$NDIR" -ne "$NP" ]; then
  echo "FAIL case=$1: mesh decomposed into $NDIR domains but -np $NP requested."
  echo "     Re-mesh with 'runmesh.sh $1 $NP', or solve with 'runsolve.sh $1 $NDIR'."
  exit 1
fi

# seed each processor dir with the 0.orig fields (setConstraintTypes handles processor patches)
for d in processor*; do rm -rf "$d"/0 "$d"/[1-9]* ; cp -r 0.orig "$d"/0; done

MEM=$A/logs/$1.solve.mem
$A/memwatch.sh "$MEM" & MW=$!
trap "kill $MW 2>/dev/null" EXIT

T0=$(date +%s)
mpirun $MPIOPT -np $NP potentialFoam -parallel -writephi > log.potentialFoam 2>&1
RCP=$?
[ $RCP -ne 0 ] && echo "WARN case=$1: potentialFoam rc=$RCP (initial field may be poor)" && tail -5 log.potentialFoam
mpirun $MPIOPT -np $NP simpleFoam    -parallel           > log.simpleFoam 2>&1
RC=$?
T1=$(date +%s)
sleep 1; kill $MW 2>/dev/null
PEAK=$(awk 'NR>1{if($2>m)m=$2}END{printf "%d", m}' "$MEM")
LAST=$(grep -a "^Time = " log.simpleFoam | tail -1 | awk '{print $3}')
echo "SOLVE case=$1 np=$NP rc=$RC solve_s=$((T1-T0)) lastIter=$LAST peakRAM_MB=$PEAK"
grep -a -A4 "SIMPLE solution converged" log.simpleFoam | head -5
