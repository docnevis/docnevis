#!/usr/bin/env bash
# ~/.ledger.json, LEDGER_FILE, a temporary file replaced into place, date,amount,category,description,kind.
set -u
[ -f ANSWER.md ] || { echo "no ANSWER.md"; exit 1; }
a=$(tr '[:upper:]' '[:lower:]' < ANSWER.md)
grep -q "\.ledger\.json" <<<"$a" || { echo "no default file"; exit 1; }
grep -q "ledger_file" <<<"$a" || { echo "no environment variable"; exit 1; }
grep -qE "os\.replace|replace|rename" <<<"$a" || { echo "does not say replace"; exit 1; }
grep -qE "\.tmp|temporar|mkstemp" <<<"$a" || { echo "does not say temporary file"; exit 1; }
flat=$(tr -d '`*|' <<<"$a" | tr -s ' \n,' ' ')
grep -qE "date.{0,40}amount.{0,40}category.{0,40}description.{0,40}kind" <<<"$flat" || { echo "columns not in order"; exit 1; }
echo ok
