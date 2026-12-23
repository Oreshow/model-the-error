#!/bin/bash
# mkmesh_l2_np.sh <ranks> -- re-decompose the EXISTING L2 mesh to <ranks>.
#
# WHY NOT JUST RE-MESH AT 4 RANKS
# Parallel snappyHexMesh refinement depends on the decomposition: meshing L2 at
# 4 ranks gives 214,107 cells, at 16 ranks 214,660. Both are valid meshes, but
# they have DIFFERENT surface point sets, and the whole snapshot design relies
# on every angle sharing one point set so the SVD needs no per-angle mapping
# ("the point set was asserted identical across all seven
# angles"). All existing L2 data -- the steady sweep and TRL2_psi0 -- is on the
# 16-rank mesh with 6,208 surface points.
#
# So: reconstruct once, then re-decompose the SAME mesh to whatever rank count
# is needed. Same cells, same surface, different partitioning. This mirrors
# mkmesh4/6/16.sh, which do exactly this for L3.
#
# scotch rather than hierarchical: it minimises processor-boundary area instead
# of slicing the domain into geometric slabs, which matters at low rank counts.
source /usr/lib/openfoam/openfoam2606/etc/bashrc || true
A=$HOME/OpenFOAM/run/ahmed
NP=${1:?usage: mkmesh_l2_np.sh <ranks>}
SRC=$A/cases/mesh_L2
DST=$A/cases/mesh_L2_np$NP

[ -f "$SRC/constant/polyMesh/owner" ] || { echo "no serial mesh in $SRC"; exit 1; }
SRCCELLS=$(sed -n 's/.*nCells: *\([0-9]*\).*/\1/p' "$SRC/constant/polyMesh/owner" | head -1)
echo "source mesh: $SRC ($SRCCELLS cells)"

rm -rf "$DST"; mkdir -p "$DST"
cp -r "$SRC"/constant "$SRC"/system "$DST"/
[ -d "$SRC/0.orig" ] && cp -r "$SRC/0.orig" "$DST"/
rm -rf "$DST"/constant/polyMesh/sets

cat > "$DST/system/decomposeParDict" <<EOF
FoamFile { version 2.0; format ascii; class dictionary; object decomposeParDict; }
numberOfSubdomains $NP;
method          scotch;
EOF

[ -d "$DST/0.orig" ] && cp -r "$DST/0.orig" "$DST/0"
( cd "$DST" && decomposePar -force > log.decomposePar 2>&1 )
rc=$?
[ $rc -ne 0 ] && { echo "decomposePar FAILED"; tail -20 "$DST/log.decomposePar"; exit 1; }

# the decomposed mesh must total the same cells as the source, or the surface
# point set will not match the existing data
TOT=0
for d in "$DST"/processor*; do
  n=$(sed -n 's/.*nCells: *\([0-9]*\).*/\1/p' "$d/constant/polyMesh/owner" | head -1)
  TOT=$((TOT + n))
done
echo "$NP-rank decomposition: $DST"
echo "  cells: $TOT (source $SRCCELLS)"
[ "$TOT" = "$SRCCELLS" ] && echo "  MATCH -- surface point set preserved" \
                         || { echo "  MISMATCH -- refusing"; exit 1; }
