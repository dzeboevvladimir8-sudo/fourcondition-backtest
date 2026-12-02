#!/bin/sh
# Runs the full study and writes each report to results/. Same --end -> same numbers.
set -e
END="${1:-2026-11-27}"
mkdir -p results
python bt.py --end "$END"            | tee "results/backtest_$END.txt"
python filters_test.py --end "$END"  | tee "results/filters_$END.txt"
