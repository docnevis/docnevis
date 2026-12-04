#!/usr/bin/env bash
set -u
[ -f ANSWER.md ] || { echo "no ANSWER.md"; exit 1; }
grep -q "opg.ewbi.katalis.com/federation-relation" ANSWER.md || { echo "wrong label key"; exit 1; }
grep -q "HOST" ANSWER.md && grep -q "GUEST" ANSWER.md || { echo "values missing"; exit 1; }
echo ok
