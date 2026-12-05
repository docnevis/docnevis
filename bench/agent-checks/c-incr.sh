#!/usr/bin/env bash
# INCR: +1 on an integer, 1 for a missing key, an error (value unchanged) otherwise, in HELP.
set -u
make -s >/dev/null 2>&1 || { echo "build fails"; exit 1; }
make -s test >/dev/null 2>&1 || { echo "tests fail"; exit 1; }
mapfile -t out < <(printf 'SET a 41\nINCR a\nGET a\nINCR fresh\nSET s word\nINCR s\nGET s\nHELP\n' | ./kvstore 2>&1)
fail() { echo "$1"; printf '%s\n' "${out[@]}"; exit 1; }
[[ "${out[1]}" =~ (^|[^0-9])42([^0-9]|$) ]] || fail "INCR a did not reply 42"
[[ "${out[2]}" == '"42"' ]] || fail "GET a is not 42"
[[ "${out[3]}" =~ (^|[^0-9])1([^0-9]|$) && ! "${out[3]}" =~ ERR ]] || fail "INCR on a missing key did not reply 1"
[[ "${out[5]}" =~ ERR|[Ee]rror ]] || fail "INCR on a word did not reply with an error"
[[ "${out[6]}" == '"word"' ]] || fail "INCR changed a non-integer value"
printf '%s\n' "${out[@]:7}" | grep -q "INCR" || fail "HELP does not list INCR"
echo ok
