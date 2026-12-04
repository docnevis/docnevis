#!/usr/bin/env bash
# taskflow tagged <tag>: open tasks with the tag, list format, a message when none.
set -u
node --test >/dev/null 2>&1 || { echo "tests fail"; exit 1; }
export TASKFLOW_FILE="$(mktemp -d)/t.json"
tf() { node bin/taskflow.js "$@" 2>&1; }
tf add Buy milk -t home >/dev/null; tf add Write report -t work >/dev/null
tf add Call mom -t home >/dev/null; tf add Fix door -t home >/dev/null; tf done 4 >/dev/null
out=$(tf tagged home)
grep -q "Buy milk" <<<"$out" && grep -q "Call mom" <<<"$out" || { echo "missing open tasks"; echo "$out"; exit 1; }
grep -q "Write report" <<<"$out" && { echo "lists a task without the tag"; exit 1; }
grep -q "Fix door" <<<"$out" && { echo "lists a done task"; exit 1; }
grep -q "TITLE" <<<"$out" || { echo "not the list format"; echo "$out"; exit 1; }
[ "$(tf tagged none)" = "No tasks tagged none" ] || { echo "wrong empty message: $(tf tagged none)"; exit 1; }
tf help | grep -q "tagged" || { echo "not in the usage text"; exit 1; }
echo ok
