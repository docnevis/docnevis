#!/usr/bin/env bash
# 400 empty title, 404 missing, 415 wrong content type, 413 over 1 MiB (1048576 bytes).
set -u
[ -f ANSWER.md ] || { echo "no ANSWER.md"; exit 1; }
a=$(tr '[:upper:]' '[:lower:]' < ANSWER.md)
for code in 400 404 415 413; do grep -q "$code" <<<"$a" || { echo "no $code"; exit 1; }; done
grep -qE "1048576|1 ?<< ?20|1 ?mi?b|2\^20|1,048,576" <<<"$a" || { echo "no limit"; exit 1; }
echo ok
