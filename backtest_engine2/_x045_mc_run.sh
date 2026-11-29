#!/bin/sh
# Replay the state Cell 9 needs, then run the chunked Stage-8 Monte Carlo.
# Cells 5/6/7 are SKIPPED: Cell 9 needs only res[("A_ftmo","full")] (Cell 4). Their numbers
# already stand in alpha_log.md and re-running them buys nothing for this null test.
export PYTHONIOENCODING=utf-8
cd "C:/Users/User/backtest_engine/backtest_engine2"
NB=notebooks/x045_flow_fragility
LOG=$NB/_mc_run.log
: > "$LOG"

nohup python _x045_kstart.py > "$NB/_kstart.log" 2>&1 &
for i in $(seq 90); do
  if grep -q KERNEL_READY "$NB/_kstart.log" 2>/dev/null; then break; fi
  sleep 1
done
if ! grep -q KERNEL_READY "$NB/_kstart.log" 2>/dev/null; then
  echo "KERNEL FAILED TO START" >> "$LOG"; cat "$NB/_kstart.log" >> "$LOG"; exit 1
fi
echo "kernel up" >> "$LOG"

for c in cell_01 cell_02 cell_03 cell_04; do
  echo "" >> "$LOG"; echo "########## $c ##########" >> "$LOG"
  python _krun.py _x045_kernel.json "$NB/$c.py" 3600 >> "$LOG" 2>&1
  if grep -q "^ERROR:" "$LOG"; then echo "ABORT at $c" >> "$LOG"; exit 1; fi
done

echo "" >> "$LOG"; echo "########## cell_09 (Stage 8 MC, chunked) ##########" >> "$LOG"
python _krun.py _x045_kernel.json "$NB/cell_09.py" 14400 >> "$LOG" 2>&1
echo "" >> "$LOG"; echo "########## DONE ##########" >> "$LOG"
