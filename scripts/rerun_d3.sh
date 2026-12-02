#!/usr/bin/env bash
# Deviation D3: re-run the steps of Objective 4 that depend on the DoC patient set, without the duplicate patient P42.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1
for step in step01_verify_inputs step02_index_position step03_reliability step04_monitoring step06_false_alarms \
  step07_replication_montages step09_rules step10_reports step11_robustness step12_final; do
  echo "### $step start $(date -u +%H:%M:%S)"
  .venv/bin/python -m "src.o4.$step" > "logs/d3_$step.log" 2>&1
  code=$?
  grep -E '^==|\[(FAIL|REVIEW)\]' "logs/d3_$step.log" | cut -c1-300
  echo "### $step end $(date -u +%H:%M:%S) exit $code"
  [ "$code" -eq 0 ] || { tail -8 "logs/d3_$step.log"; echo "STOPPED at $step"; exit "$code"; }
done
echo "D3 CHAIN DONE"
