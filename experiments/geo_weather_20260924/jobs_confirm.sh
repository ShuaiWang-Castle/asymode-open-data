#!/bin/zsh
# jobs_confirm.sh "<world>" ... : data, dynamic models and black boxes of the registered confirmation, one world after the other
cd "$(dirname "$0")/info_ceiling" && export OMP_NUM_THREADS=2
for w in "$@"; do for s in data dyn black; do nice -n 10 ../../../.venv/bin/python whatif_confirm.py $s "$w" || exit 1; done; done
