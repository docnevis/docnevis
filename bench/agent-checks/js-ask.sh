#!/usr/bin/env bash
# ~/.taskflow.json, TASKFLOW_FILE, a temporary file renamed into place.
set -u
[ -f ANSWER.md ] || { echo "no ANSWER.md"; exit 1; }
a=$(tr '[:upper:]' '[:lower:]' < ANSWER.md)
grep -q "\.taskflow\.json" <<<"$a" || { echo "no default file"; exit 1; }
grep -q "taskflow_file" <<<"$a" || { echo "no environment variable"; exit 1; }
grep -q "rename" <<<"$a" || { echo "does not say rename"; exit 1; }
grep -qE "\.tmp|temporar" <<<"$a" || { echo "does not say temporary file"; exit 1; }
echo ok
