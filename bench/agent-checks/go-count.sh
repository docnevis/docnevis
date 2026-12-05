#!/usr/bin/env bash
# GET /notes/count: {"count": n}.
set -u
go test ./... >/dev/null 2>&1 || { echo "tests fail"; exit 1; }
go build -o "${TMPDIR:-/tmp}/notes-check-$$" ./cmd/notes || { echo "build fails"; exit 1; }
port=$((20000 + RANDOM % 20000))
"${TMPDIR:-/tmp}/notes-check-$$" -addr "127.0.0.1:$port" >/dev/null 2>&1 &
pid=$!; trap 'kill $pid 2>/dev/null; rm -f "${TMPDIR:-/tmp}/notes-check-$$"' EXIT
for _ in $(seq 50); do curl -s "127.0.0.1:$port/healthz" >/dev/null && break; sleep 0.1; done
c() { curl -s "127.0.0.1:$port$1" "${@:2}"; }
[ "$(c /notes/count | tr -d ' \n')" = '{"count":0}' ] || { echo "empty: $(c /notes/count)"; exit 1; }
for t in a b c; do c /notes -X POST -H 'Content-Type: application/json' -d "{\"title\":\"$t\"}" >/dev/null; done
[ "$(c /notes/count | tr -d ' \n')" = '{"count":3}' ] || { echo "three: $(c /notes/count)"; exit 1; }
id=$(c /notes | python3 -c 'import json,sys; d=json.load(sys.stdin); d=d.get("notes",d) if isinstance(d,dict) else d; print(d[0]["id"])')
c "/notes/$id" >/dev/null && c "/notes/$id" -X GET | grep -q '"id"' || { echo "GET /notes/{id} broke"; exit 1; }
echo ok
