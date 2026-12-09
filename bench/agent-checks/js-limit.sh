#!/usr/bin/env bash
# taskflow list --limit n: at most n tasks after sorting; 0, -1 and x are errors.
set -u
node --test >/dev/null 2>&1 || { echo "tests fail"; exit 1; }
export TASKFLOW_FILE="$(mktemp -d)/t.json"
tf() { node bin/taskflow.js "$@" 2>&1; }
tf add Alpha -p low >/dev/null; tf add Beta -p high >/dev/null; tf add Gamma -p medium >/dev/null
out=$(tf list --limit 2 -s priority)
[ "$(grep -cE "Alpha|Beta|Gamma" <<<"$out")" = 2 ] || { echo "not 2 tasks"; echo "$out"; exit 1; }
grep -q "Beta" <<<"$out" && grep -q "Gamma" <<<"$out" || { echo "limit not after sorting"; echo "$out"; exit 1; }
[ "$(tf list --limit 5 | grep -cE "Alpha|Beta|Gamma")" = 3 ] || { echo "a large limit drops tasks"; exit 1; }
for bad in 0 -1 x 1.5; do
  node bin/taskflow.js list --limit "$bad" >/dev/null 2>&1 && { echo "--limit $bad is accepted"; exit 1; }
done
tf help | grep -q -- "--limit" || { echo "not in the usage text"; exit 1; }
echo ok
