#!/bin/zsh
# E3: base world first, then training sizes, then the other worlds (sequential, two threads)
cd "$(dirname "$0")/info_ceiling"; export OMP_NUM_THREADS=2; P=../../../.venv/bin/python
one() { for k in none own contagion frozen shared; do nice -n 10 $P whatif.py fit "$1" $2 $k > /dev/null || return 1; done; nice -n 10 $P whatif.py black "$1" $2 && nice -n 10 $P whatif.py score "$1" $2; }
for a in "$@"; do w="${a%%:*}"; s="${a##*:}"; [ -f "../../../runs/geo_weather_20260924/whatif/data_${w// /_}.npz" ] || nice -n 10 $P whatif.py data "$w"; one "$w" $s; done
