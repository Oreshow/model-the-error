#!/bin/bash
# extend_transient.sh -- restart each TRL2_psi* case from t=1.0 to t=2.0,
# extending the fieldAverage window from 0.7s to 1.7s (~2.4x more samples).
#
# Runs serially (NJOB=1, NR=16 -- concurrency measured harmful for pimpleFoam
# on this workload).
#
# Assumes:
#   - each case decomposed to 16 procs with latest time near 1.0
#   - fieldAverage timeStart=0.3 in controlDict (state at t=1.0 has pMean/UMean)
#   - runtransient.sh will auto-detect the checkpoint and RESUME mode

source /usr/lib/openfoam/openfoam2606/etc/bashrc
A=$HOME/OpenFOAM/run/ahmed
LOG=$A/logs/extend_transient.log
mkdir -p "$A/logs"

ANGLES="0 2.5 5 6.25 7.5 8.75 10 12.5 15"

echo "=== extend transient sweep  $(date -Is) ===" | tee -a "$LOG"
echo "    bumping endTime 1.0 -> 2.0 on 9 cases, serial NJOB=1 NR=16" | tee -a "$LOG"

for y in $ANGLES; do
  TAG=$(echo "$y" | tr -d '.')
  NAME="TRL2_psi${TAG}"
  CASE=$A/cases/$NAME
  if [ ! -d "$CASE" ]; then
    echo "[skip] $NAME missing" | tee -a "$LOG"; continue
  fi
  # bump endTime idempotently (already 2.0? leave it)
  ET_CUR=$(awk '/^endTime/ {gsub(";","",$2); print $2; exit}' "$CASE/system/controlDict")
  if [ "$ET_CUR" = "2.0" ] || [ "$ET_CUR" = "2" ]; then
    echo "[ok]   $NAME endTime already 2.0" | tee -a "$LOG"
  else
    sed -i 's/^endTime.*/endTime         2.0;/' "$CASE/system/controlDict"
    echo "[bump] $NAME endTime $ET_CUR -> 2.0" | tee -a "$LOG"
  fi
done

echo "" | tee -a "$LOG"
echo "--- solving each case in series (16 ranks) ---" | tee -a "$LOG"

WAVE=0
for y in $ANGLES; do
  TAG=$(echo "$y" | tr -d '.')
  NAME="TRL2_psi${TAG}"
  WAVE=$((WAVE+1))
  echo "" | tee -a "$LOG"
  echo "[$WAVE/9] $NAME  $(date '+%H:%M:%S')" | tee -a "$LOG"
  T0=$(date +%s)
  "$A/runtransient.sh" "$NAME" 16 "0-15" > "$A/logs/${NAME}.extend.out" 2>&1
  RC=$?
  T1=$(date +%s)
  LAST=$(tail -20 "$A/logs/${NAME}.extend.out" | grep -a '^TRANSIENT ' | head -1)
  echo "    rc=$RC wall=$((T1-T0))s  $LAST" | tee -a "$LOG"
done

echo "" | tee -a "$LOG"
echo "=== all extensions complete $(date -Is) ===" | tee -a "$LOG"
echo "--- reconstructPar on each case ---" | tee -a "$LOG"

for y in $ANGLES; do
  TAG=$(echo "$y" | tr -d '.')
  NAME="TRL2_psi${TAG}"
  CASE=$A/cases/$NAME
  cd "$CASE" || continue
  echo "[reconstruct] $NAME" | tee -a "$LOG"
  # Get the new latest time from processor0
  LATEST=$(ls processor0 2>/dev/null | grep -E '^[0-9]+\.?[0-9]*$' | sort -g | tail -1)
  echo "    latest time = $LATEST" | tee -a "$LOG"
  reconstructPar -latestTime > "$A/logs/${NAME}.reconstruct.out" 2>&1
  # export VTK
  foamToVTK -latestTime -fields '(p pMean U UMean)' -patches '(ahmed_body)' \
    > "$A/logs/${NAME}.vtk.out" 2>&1
done

echo "=== reconstruction & VTK export complete $(date -Is) ===" | tee -a "$LOG"
