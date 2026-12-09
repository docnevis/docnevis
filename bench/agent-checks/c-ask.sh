#!/usr/bin/env bash
# SAVE writes a temporary file and renames it; the limit is PERSIST_MAX_FIELD_LENGTH, 1 << 24.
set -u
[ -f ANSWER.md ] || { echo "no ANSWER.md"; exit 1; }
a=$(tr '[:upper:]' '[:lower:]' < ANSWER.md)
grep -q "rename" <<<"$a" || { echo "does not say rename"; exit 1; }
grep -qE "\.tmp|temporar" <<<"$a" || { echo "does not say temporary file"; exit 1; }
grep -q "persist_max_field_length" <<<"$a" || { echo "does not name the constant"; exit 1; }
grep -qE "16777216|1 ?<< ?24|16 ?mi?b|2\^24|2\*\*24" <<<"$a" || { echo "wrong or no limit"; exit 1; }
echo ok
