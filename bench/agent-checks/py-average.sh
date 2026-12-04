#!/usr/bin/env bash
# ledger average [--category NAME]: expenses only, two decimals, "No expenses".
set -u
PYTHONPATH=src python3 -m unittest discover -s test >/dev/null 2>&1 || { echo "tests fail"; exit 1; }
export LEDGER_FILE="$(mktemp -d)/l.json"
lg() { PYTHONPATH=src python3 -m ledger "$@" 2>&1; }
[ "$(lg average)" = "No expenses" ] || { echo "empty: $(lg average)"; exit 1; }
lg add 12.50 food >/dev/null; lg add 7 food >/dev/null; lg add 3 travel >/dev/null
lg add 1000 salary --income >/dev/null
[ "$(lg average)" = "7.50" ] || { echo "all: $(lg average)"; exit 1; }
[ "$(lg average --category food)" = "9.75" ] || { echo "food: $(lg average --category food)"; exit 1; }
[ "$(lg average --category rent)" = "No expenses" ] || { echo "rent: $(lg average --category rent)"; exit 1; }
echo ok
