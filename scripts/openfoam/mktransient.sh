#!/bin/bash
# usage: mktransient.sh <baseMeshCase> <newCaseName> <yawDeg> [endTime_s] [avgStart_s] [deltaT_s]
#
# Build a TRANSIENT (URANS, k-omega SST) case reusing an already-snapped mesh,
# exactly as mkyaw.sh does for the steady cases.
#
# WHY: The 25 deg slant is the critical Ahmed angle and
# the flow is bistable between attached-with-C-pillar-vortices and fully
# separated. Steady RANS does not converge on it -- drag settles but lift sits
# in a limit cycle -- so Delta(psi) is not a deterministic function of psi and
# the SVD spends modes fitting iteration phase instead of yaw. Our steady
# psi=0 field is 12.9% asymmetric when symmetry demands zero.
#
# A time-average of a transient run IS a well-defined target field, which a
# steady-RANS limit cycle is not. This is the real fix, and the one thing a
# faster machine alone cannot buy.
#
# Timestep sizing: finest HF cell is ~9.8 mm (level 7 off a 1.25 m background),
# freestream 40 m/s, so CFL=1 needs dt=244 us. Default dt=1e-4 s gives CFL~0.4
# there, comfortable for PIMPLE with 2 outer correctors.
# One body flow-through = 1.044/40 = 26.1 ms. Default endTime 0.5 s is ~19
# flow-throughs; averaging starts at 0.15 s (~6 flow-throughs) to let the
# initial transient wash out.
set -u
A=$HOME/OpenFOAM/run/ahmed
B=$A/cases/$1
C=$A/cases/$2
YAW=$3
ET=${4:-0.5}
AS=${5:-0.15}
DT=${6:-1e-4}
MAXCO=${7:-5}      # measured optimum; see the controlDict note below
NP=${8:-4}         # ranks this case will run on -- must match the base mesh

[ -d "$B" ] || { echo "no base case $B"; exit 1; }
rm -rf "$C"; mkdir -p "$C"
cp -r "$B"/constant "$B"/system "$B"/0.orig "$C"/ 2>/dev/null
rm -rf "$C"/constant/polyMesh/sets

# reuse the decomposed mesh from the base case
for d in "$B"/processor*; do
  n=$(basename "$d"); mkdir -p "$C/$n"; cp -r "$d/constant" "$C/$n"/
done

UX=$(awk -v y="$YAW" 'BEGIN{printf "%.6f", 40*cos(y*3.14159265358979/180)}')
UY=$(awk -v y="$YAW" 'BEGIN{printf "%.6f", 40*sin(y*3.14159265358979/180)}')
sed -i -e "s/^flowVelocity.*/flowVelocity         ($UX $UY 0);/" \
  "$C/0.orig/include/initialConditions"

# ---- transient turbulence: URANS keeps the existing k-omega SST closure ----
cat > "$C/constant/turbulenceProperties" <<'EOF'
FoamFile { version 2.0; format ascii; class dictionary; object turbulenceProperties; }
simulationType RAS;
RAS { RASModel kOmegaSST; turbulence on; printCoeffs on; }
EOF

# ---- schemes: second-order in time, keep the spatial schemes ----------------
sed -e "s/^ddtSchemes.*/ddtSchemes      { default backward; }/" \
    "$B/system/fvSchemes" > "$C/system/fvSchemes"

# ---- PIMPLE solution --------------------------------------------------------
cat > "$C/system/fvSolution" <<'EOF'
FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }
solvers
{
    // GAMG settings left as measured-best. cacheAgglomeration was benchmarked
    // (logs/fastbench.csv) and came out 1.7% SLOWER at fixed dt, so it is NOT
    // enabled: the agglomeration rebuild is cheap relative to the solve here,
    // and caching costs memory per rank -- which matters now that four jobs
    // share the machine.
    p
    {
        solver          GAMG;
        smoother        GaussSeidel;
        tolerance       1e-6;
        relTol          0.01;
    }
    pFinal          { $p; relTol 0; }
    // potentialFoam solves for the velocity potential Phi and needs its own
    // entry. Omitting it aborts with "Entry 'Phi' not found in stream/solvers"
    // -- and because runtransient.sh only WARNS on a potentialFoam failure,
    // pimpleFoam then starts from a uniform field and wastes physical time
    // washing out an initial transient that should never have existed.
    Phi             { $p; relTol 0; }
    "(U|k|omega)"
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-7;
        relTol          0.1;
        nSweeps         1;
    }
    "(U|k|omega)Final" { $U; relTol 0; }
}
PIMPLE
{
    nOuterCorrectors            3;
    nCorrectors                 1;
    nNonOrthogonalCorrectors    0;
    turbOnFinalIterOnly         false;
}
relaxationFactors
{
    // Under-relax the NON-final outer iterations so the outer loop actually
    // converges; leave the final iteration at 1 to keep the timestep
    // time-accurate. All-1 factors made the outer correctors a no-op
    // (p residual dropped only 1.28x across the loop, measured).
    fields
    {
        p               0.3;
        pFinal          1;
    }
    equations
    {
        U               0.7;
        UFinal          1;
        "(k|omega)"     0.7;
        "(k|omega)Final" 1;
    }
}
EOF

# ---- controlDict ------------------------------------------------------------
# writeInterval is deliberately coarse: the 1.44M-cell field is ~500 MB and we
# only need the time-AVERAGE, not the instantaneous snapshots.
cat > "$C/system/controlDict" <<EOF
FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }
application     pimpleFoam;
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         $ET;
deltaT          $DT;
writeControl    runTime;
writeInterval   $(awk -v e="$ET" 'BEGIN{printf "%.6g", e/4}');
purgeWrite      2;
writeFormat     binary;
writePrecision  8;
writeCompression off;
timeFormat      general;
timePrecision   8;
runTimeModifiable true;

// ADAPTIVE TIMESTEPPING -- measured, not assumed (logs/dtbench.csv).
// From an identical developed field, wall time to reach the same physical time:
//     fixed dt=1e-4      726.2 s   Cd 0.27419   (baseline)
//     adaptive maxCo 3   474.0 s   Cd 0.27612   1.53x   +0.70% Cd
//     adaptive maxCo 5   313.1 s   Cd 0.27781   2.32x   +1.32% Cd
//     adaptive maxCo 10  232.2 s   Cd 0.28910   3.13x   +5.44% Cd  <- BROKEN
// maxCo 10 was rejected: Cd drifts +5.4% and the final-sample Cd diverges to
// 0.368 against a 0.289 mean, i.e. the solution is coming apart rather than
// converging. maxCo 5 is the practical ceiling.
// The 2.32x understates the steady-state gain because dt was still ramping
// (1e-4 -> 2.6e-4) when the benchmark ended.
adjustTimeStep  yes;
maxCo           $MAXCO;
// Cap dt so it cannot outrun the physics we are trying to resolve: one body
// flow-through is 26.1 ms, so 1e-3 keeps at least ~26 steps per flow-through
// even if the CFL limit would allow more.
maxDeltaT       1e-3;

functions
{
    #include "forceCoeffs"
    fieldAverage
    {
        type            fieldAverage;
        libs            (fieldFunctionObjects);
        timeStart       $AS;
        writeControl    writeTime;
        fields
        (
            p { mean on; prime2Mean off; base time; }
            U { mean on; prime2Mean off; base time; }
        );
    }
    yPlus
    {
        type            yPlus;
        libs            (fieldFunctionObjects);
        writeControl    writeTime;
        patches         (ahmed_bodyGroup);
    }
    courant
    {
        type            CourantNo;
        libs            (fieldFunctionObjects);
        writeControl    writeTime;
    }
}
EOF

# forceCoeffs writes every step in the steady case; keep that for the transient
# so the lift limit cycle is resolved in time.
cp "$B/system/forceCoeffs" "$C/system/forceCoeffs" 2>/dev/null

if grep -rq "@[A-Z_]*@" "$C/system/" "$C/0.orig/" 2>/dev/null; then
  echo "FAIL $2: unsubstituted tokens remain:"
  grep -rHn "@[A-Z_]*@" "$C/system/" "$C/0.orig/" 2>/dev/null
  exit 1
fi

NSTEP=$(awk -v e="$ET" -v d="$DT" 'BEGIN{printf "%d", e/d}')
echo "$2: yaw=${YAW}deg  U=($UX $UY 0)  endTime=${ET}s  dt=${DT}s  steps=$NSTEP  avgStart=${AS}s"
echo "     one flow-through = 26.1 ms, so endTime is $(awk -v e="$ET" 'BEGIN{printf "%.0f", e/0.0261}') flow-throughs"
