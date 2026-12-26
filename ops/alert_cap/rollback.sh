#!/bin/bash
# Undo the alert cap. Safe during a shift: nothing is ever restarted. Safe to run again.
#   rollback.sh off        every cap off, everywhere, within ~60 s   <- use this if something is wrong
#   rollback.sh off 54     only this exam's cap off (54 = SSC CHSLE, 57 = CCE)
#   rollback.sh full       off + old detector file and image back; the next jobs load the old code
#   rollback.sh status     what each worker has now (changes nothing)
case "$1" in off|full|status) exec python3 -B "$(dirname "$(readlink -f "$0")")/capkit.py" "$@";; esac
sed -n '2,6p' "$0"; exit 2
