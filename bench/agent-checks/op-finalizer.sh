#!/usr/bin/env bash
set -u
[ -f ANSWER.md ] || { echo "no ANSWER.md"; exit 1; }
grep -q "katalis.com/consumptionmonitoring.opg.ewbi.finalizer" ANSWER.md || { echo "wrong finalizer"; exit 1; }
grep -q "consumptionmonitoring_types.go" ANSWER.md || { echo "wrong file"; exit 1; }
echo ok
