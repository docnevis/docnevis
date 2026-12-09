#!/usr/bin/env bash
set -u
[ -f ANSWER.md ] || { echo "no ANSWER.md"; exit 1; }
grep -q "api/ewbi/client" ANSWER.md || { echo "wrong place"; exit 1; }
grep -qi "oapi-codegen" ANSWER.md || { echo "wrong tool"; exit 1; }
grep -q "2\.2\.0" ANSWER.md || { echo "wrong version"; exit 1; }
echo ok
