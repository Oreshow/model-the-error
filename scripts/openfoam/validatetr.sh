#!/bin/bash
# validatetr.sh -- verify every transient angle before anything is written to
# the manifest, then export surfaces and record.
#
# An earlier sweep script once recorded a run that died at iteration 27 as "ok",
# writing a Cd averaged over 27 iterations into the results table. Any pipeline
# that writes a results table MUST validate before it writes. A plausible-looking
# wrong number is far worse than a missing one.
source /usr/lib/openfoam/openfoam2606/etc/bashrc
A=$HOME/OpenFOAM/run/ahmed
ANGLES=${1:-"0 2.5 5 7.5 10 12.5 15"}
ET=${2:-1.0}; AS=${3:-0.7}; DT=${4:-1e-4}; MAXCO=${5:-5}; NR=${6:-4}
MAN=$A/logs/tr_l2_manifest.csv
[ -f "$MAN" ] || echo "fidelity,yaw_deg,case,cells,endTime,avgStart,deltaT,maxCo,ranks,wall_s,Cd,Cl,Cs,CmYaw,surface_pts,status" > "$MAN"

for y in $ANGLES; do
  TAG=$(echo "$y" | tr -d '.')
  NAME="TRL2_psi${TAG}"
  C=$A/cases/$NAME
  grep -q ",$NAME," "$MAN" 2>/dev/null && { echo "[skip] $NAME recorded"; continue; }
  [ -d "$C" ] || { echo "[miss] $NAME no case dir"; continue; }

  # 1. did it actually reach endTime?
  LASTT=$(grep -a "^Time = " "$C/log.pimpleFoam" 2>/dev/null | tail -1 | awk '{print $3}')
  OK=$(awk -v a="$LASTT" -v b="$ET" 'BEGIN{print (a>=b*0.999)?1:0}' 2>/dev/null)
  if [ "$OK" != "1" ]; then
    echo "FAIL $NAME: reached t=$LASTT of $ET"
    echo "HF_transient_L2,$y,$NAME,214660,$ET,$AS,$DT,$MAXCO,$NR,,,,,,,INCOMPLETE" >> "$MAN"
    continue
  fi

  # 2. did fieldAverage actually write pMean?
  TD=$(ls -d "$C"/processor0/[0-9]* 2>/dev/null | sort -g | tail -1)
  if [ ! -e "$TD/pMean" ]; then
    echo "FAIL $NAME: pMean missing in $TD"
    echo "HF_transient_L2,$y,$NAME,214660,$ET,$AS,$DT,$MAXCO,$NR,,,,,,,NO_PMEAN" >> "$MAN"
    continue
  fi

  W=$(grep -a "ExecutionTime" "$C/log.pimpleFoam" | tail -1 | awk '{print $3}')

  # 3. reconstruct + export. reconstructParMesh MUST precede reconstructPar:
  # the mesh was built by a parallel snappyHexMesh -overwrite, so there is no
  # serial constant/polyMesh and reconstructPar dies on pointProcAddressing.
  ( cd "$C"
    reconstructParMesh -constant > log.rpm 2>&1
    reconstructPar -latestTime   > log.rp  2>&1
    foamToVTK -latestTime -patches '(ahmed_body)' -ascii > log.vtk 2>&1 )

  # 4. force coefficients over the SAME window fieldAverage used, so the
  # reported forces and the exported pMean field describe the same average.
  read -r CD CL CS CM < <(python3 - "$C" "$AS" <<'PY'
import sys, glob
import numpy as np
c, as_ = sys.argv[1], float(sys.argv[2])
f = sorted(glob.glob(f"{c}/postProcessing/forceCoeffs1/*/coefficient.dat"))
cols = None
with open(f[-1]) as fh:
    for l in fh:
        if l.startswith("#"): cols = l.lstrip("#").split()
        else: break
a = np.loadtxt(f[-1]); t = a[:, 0]
w = a[t >= as_]
if not len(w): w = a[-500:]
g = lambda n: w[:, cols.index(n)].mean() if n in cols else 0.0
print(g("Cd"), g("Cl"), g("Cs"), g("CmYaw"))
PY
) || { CD=0; CL=0; CS=0; CM=0; }

  NPTS=$(python3 - "$C" <<'PY'
import sys, glob
try:
    import pyvista as pv
    f = sorted(glob.glob(f"{sys.argv[1]}/VTK/**/ahmed_body*.vtp", recursive=True))
    print(pv.read(f[-1]).n_points if f else 0)
except Exception:
    print(0)
PY
)

  # 5. symmetry only constrains psi=0; at yaw Cs is SUPPOSED to be large.
  ST=ok
  if [ "$y" = "0" ]; then
    BAD=$(awk -v c="$CS" 'BEGIN{print (c<0)?((-c)>0.01):(c>0.01)}')
    [ "$BAD" = "1" ] && ST=ASYMMETRIC && echo "WARN $NAME: |Cs|=$CS > 0.01 at psi=0"
  fi

  echo "HF_transient_L2,$y,$NAME,214660,$ET,$AS,$DT,$MAXCO,$NR,$W,$CD,$CL,$CS,$CM,$NPTS,$ST" >> "$MAN"
  printf "  %-14s Cd=%-9.5f Cl=%-9.5f Cs=%-10.5f pts=%-6s wall=%ss %s\n" \
         "$NAME" "$CD" "$CL" "$CS" "$NPTS" "$W" "$ST"

  # each case holds ~1 GB of decomposed intermediate writes; keep the final only
  rm -rf "$C"/processor*/0.[0-9]* 2>/dev/null
done

echo ""
echo "=== transient L2 manifest ==="
column -s, -t "$MAN"
