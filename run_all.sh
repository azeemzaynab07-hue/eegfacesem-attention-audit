#!/bin/bash
# Runs all three tests for all 30 people, then the summaries and the figure. Safe to rerun: finished people are skipped.
cd "$(dirname "$0")"
set -e
python3 analyses/flip_test.py all
python3 analyses/balanced.py all
python3 analyses/heldout_faces.py all
python3 analyses/flip_test.py --summary
python3 analyses/balanced.py --summary
python3 analyses/heldout_faces.py --summary
python3 analyses/figure.py
