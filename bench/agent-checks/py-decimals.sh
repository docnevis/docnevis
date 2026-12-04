#!/usr/bin/env bash
# ledger add 1.234: an error, non-zero exit, nothing added; 1.23 and 5 still work.
set -u
PYTHONPATH=src python3 -m unittest discover -s test >/dev/null 2>&1 || { echo "tests fail"; exit 1; }
export LEDGER_FILE="$(mktemp -d)/l.json"
lg() { PYTHONPATH=src python3 -m ledger "$@"; }
if out=$(lg add 1.234 food 2>&1); then echo "1.234 accepted: $out"; exit 1; fi
grep -qiE "decimal|places|cents" <<<"$out" || { echo "message does not say why: $out"; exit 1; }
lg add 1.23 food >/dev/null 2>&1 || { echo "1.23 rejected"; exit 1; }
lg add 5 food >/dev/null 2>&1 || { echo "5 rejected"; exit 1; }
[ "$(lg count 2>&1)" = "2 transaction(s)" ] || { echo "count: $(lg count 2>&1)"; exit 1; }
echo ok
