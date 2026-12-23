#!/bin/bash
# usage: runmesh.sh <caseName> [nRanks=4]
source /usr/lib/openfoam/openfoam2606/etc/bashrc
A=$HOME/OpenFOAM/run/ahmed
C=$A/cases/$1
NP=${2:-4}
# domain is 20 x 8 x 8 m (x-dominant); splits chosen to keep subdomains near-cubic
case $NP in
  2)  NXYZ="(2 1 1)";;  4)  NXYZ="(2 2 1)";;  6)  NXYZ="(3 2 1)";;
  8)  NXYZ="(4 2 1)";;  12) NXYZ="(3 2 2)";;  16) NXYZ="(4 2 2)";;
  20) NXYZ="(5 2 2)";;  22) NXYZ="(11 2 1)";; 24) NXYZ="(6 2 2)";;
  32) NXYZ="(8 2 2)";;  44) NXYZ="(11 2 2)";;
  *) echo "unsupported NP=$NP (have 2 4 6 8 12 16 20 22 24 32 44)"; exit 1;;
esac
# 22 physical cores in this WSL; beyond that mpirun needs hyperthreads (bad for a
# bandwidth-bound solver). Only pass --use-hwthread-cpus when actually oversubscribing.
PHYS=$(lscpu -p=CORE 2>/dev/null | grep -vc '^#')
MPIOPT=""
[ "$NP" -gt "${PHYS:-22}" ] && MPIOPT="--use-hwthread-cpus"

cd "$C"
sed -i -e "s/^numberOfSubdomains .*/numberOfSubdomains $NP;/" \
       -e "s/n (.*)/n $NXYZ;/" system/decomposeParDict

MEM=$A/logs/$1.mem
$A/memwatch.sh "$MEM" & MW=$!
trap "kill $MW 2>/dev/null" EXIT

rm -rf processor* log.*
T0=$(date +%s)
blockMesh             > log.blockMesh 2>&1             || { echo FAIL blockMesh; tail -5 log.blockMesh; exit 1; }
surfaceFeatureExtract > log.surfaceFeatureExtract 2>&1 || { echo FAIL sfe; tail -5 log.surfaceFeatureExtract; exit 1; }
decomposePar          > log.decomposePar 2>&1          || { echo FAIL decomposePar; tail -5 log.decomposePar; exit 1; }
mpirun $MPIOPT -np $NP snappyHexMesh -overwrite -parallel > log.snappyHexMesh 2>&1
RC=$?
T1=$(date +%s)
sleep 1; kill $MW 2>/dev/null

PEAK=$(awk 'NR>1{if($2>m)m=$2; if($3>s)s=$3}END{printf "%d %d", m, s}' "$MEM")
CELLS=NA
if [ $RC -eq 0 ]; then
  mpirun $MPIOPT -np $NP checkMesh -parallel -constant > log.checkMesh 2>&1
  CELLS=$(grep -m1 -E "^ *cells: *[0-9]+" log.checkMesh | awk '{print $2}')
fi
echo "RESULT case=$1 np=$NP rc=$RC mesh_s=$((T1-T0)) cells=$CELLS peakRAM_MB_swap_MB=$PEAK"
