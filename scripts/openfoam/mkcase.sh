#!/bin/bash
# usage: mkcase.sh <caseName> <yawDeg> <preset L0..L4> [stlBaseName]
#   stlBaseName defaults to ahmed_25deg_m (no .stl suffix), e.g. ahmed_35deg_m
set -e
A=$HOME/OpenFOAM/run/ahmed
NAME=$1; YAW=$2; P=$3; STL=${4:-ahmed_25deg_m}
C=$A/cases/$NAME

if [ ! -f "$A/template/constant/triSurface/$STL.stl" ]; then
  echo "FAIL: no such STL: $A/template/constant/triSurface/$STL.stl"; exit 1
fi
rm -rf "$C"; mkdir -p "$A/cases"
cp -r "$A/template" "$C"
rm -f "$C/system/snappyHexMeshDict.template"

case $P in
  L0) SMIN=3; SMAX=4; FEAT=4; B1=1; B2=2; B3=3; DN=4; DF=3; NB=0; NG=0;;
  # L1 carries 3 prism layers (was 0). An L1/L2 fidelity pair must differ ONLY
  # by mesh refinement; layers-vs-no-layers would confound refinement with a
  # near-wall treatment change and Delta would no longer be pure mesh error.
  L1) SMIN=4; SMAX=5; FEAT=5; B1=2; B2=3; B3=4; DN=5; DF=4; NB=3; NG=3;;
  L2) SMIN=5; SMAX=6; FEAT=6; B1=3; B2=4; B3=5; DN=6; DF=5; NB=3; NG=3;;
  L3) SMIN=6; SMAX=7; FEAT=7; B1=4; B2=5; B3=6; DN=7; DF=6; NB=3; NG=3;;
  L4) SMIN=7; SMAX=8; FEAT=8; B1=5; B2=6; B3=7; DN=8; DF=7; NB=3; NG=3;;
  *) echo "unknown preset $P"; exit 1;;
esac
if [ "$NB" -gt 0 ]; then DOL=true; else DOL=false; fi

sed -e "s/@STL@/$STL/g" \
    -e "s/@DOLAYERS@/$DOL/" -e "s/@FEAT@/$FEAT/" \
    -e "s/@SURFMIN@/$SMIN/" -e "s/@SURFMAX@/$SMAX/" \
    -e "s/@DNEAR@/$DN/" -e "s/@DFAR@/$DF/" \
    -e "s/@BOX1@/$B1/" -e "s/@BOX2@/$B2/" -e "s/@BOX3@/$B3/" \
    -e "s/@NLAYBODY@/$NB/" -e "s/@NLAYGND@/$NG/" \
    -e "s/@MAXLOCAL@/6000000/" -e "s/@MAXGLOBAL@/40000000/" \
    "$A/template/system/snappyHexMeshDict.template" > "$C/system/snappyHexMeshDict"

# surfaceFeatureExtractDict is copied verbatim from the template, so its @STL@
# key must be substituted in place. snappyHexMeshDict is generated above.
sed -i -e "s/@STL@/$STL/g" "$C/system/surfaceFeatureExtractDict"

# keep only the STL this case actually uses, so a stale sibling can never be
# picked up by a mis-substituted dict
find "$C/constant/triSurface" -name '*.stl' ! -name "$STL.stl" -delete

# yaw -> inlet velocity vector (U = 40 m/s)
UX=$(awk -v y="$YAW" 'BEGIN{printf "%.6f", 40*cos(y*3.14159265358979/180)}')
UY=$(awk -v y="$YAW" 'BEGIN{printf "%.6f", 40*sin(y*3.14159265358979/180)}')
sed -i -e "s/@UX@/$UX/" -e "s/@UY@/$UY/" "$C/0.orig/include/initialConditions"

# @AVGSTART@ must be substituted too -- fieldAverage reads it as a scalar and the
# solver dies with a FATAL IO ERROR if the raw token survives. mkyaw.sh did this
# but mkcase.sh did not, so any mkcase-only case (bench, mesh_L*) was unrunnable.
sed -i -e "s/@ENDTIME@/2000/" -e "s/@WRITEINT@/500/" -e "s/@AVGSTART@/1500/" "$C/system/controlDict"

# fail loudly if any placeholder survived, rather than at solve time
CHECK="$C/system/controlDict $C/system/snappyHexMeshDict $C/system/surfaceFeatureExtractDict $C/0.orig/include/initialConditions"
if grep -q "@[A-Z_]*@" $CHECK 2>/dev/null; then
  echo "FAIL $C: unsubstituted tokens remain:"
  grep -Hn "@[A-Z_]*@" $CHECK 2>/dev/null
  exit 1
fi

echo "case=$C preset=$P yaw=${YAW}deg U=($UX $UY 0) layers=$NB stl=$STL"
