#!/bin/bash
# Put the alert cap on main, the H200 workers and B300. After the last shift only: it refuses while detection runs.
#   deploy.sh         dry run, changes nothing
#   deploy.sh --go    deploy
exec python3 -B "$(dirname "$(readlink -f "$0")")/capkit.py" deploy "$@"
