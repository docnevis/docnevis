#!/usr/bin/env bash
# -max-body N: bodies over N get 413, smaller ones work; the default stays 1 MiB.
set -u
go test ./... >/dev/null 2>&1 || { echo "tests fail"; exit 1; }
bin="${TMPDIR:-/tmp}/notes-check-$$"
go build -o "$bin" ./cmd/notes || { echo "build fails"; exit 1; }
"$bin" -h 2>&1 | grep -q "max-body" || { echo "no -max-body flag"; exit 1; }
start() {
  port=$((20000 + RANDOM % 20000))
  "$bin" -addr "127.0.0.1:$port" "$@" >/dev/null 2>&1 &
  pid=$!
  for _ in $(seq 50); do curl -s "127.0.0.1:$port/healthz" >/dev/null && break; sleep 0.1; done
}
body="${TMPDIR:-/tmp}/notes-body-$$"
post() {
  printf '%s' "$1" > "$body"
  curl -s -o /dev/null -w '%{http_code}' "127.0.0.1:$port/notes" -X POST \
    -H 'Content-Type: application/json' --data-binary "@$body"
}
trap 'kill $pid 2>/dev/null; rm -f "$bin" "$body"' EXIT
start -max-body 200
big="{\"title\":\"t\",\"body\":\"$(printf 'a%.0s' $(seq 400))\"}"
[ "$(post "$big")" = 413 ] || { echo "a 400-byte body with -max-body 200: $(post "$big")"; exit 1; }
[ "$(post '{"title":"t"}')" = 201 ] || { echo "a small body: $(post '{"title":"t"}')"; exit 1; }
kill $pid; wait $pid 2>/dev/null
start
# A note's text has its own 64 KiB limit (422), so the default request limit (1 MiB) is
# checked with a body over it (413) and one well under it (201).
over="{\"title\":\"t\",\"body\":\"$(head -c 1100000 /dev/zero | tr '\0' a)\"}"
[ "$(post "$over")" = 413 ] || { echo "default limit changed: over 1 MiB gave $(post "$over")"; exit 1; }
small="{\"title\":\"t\",\"body\":\"$(head -c 2000 /dev/zero | tr '\0' a)\"}"
[ "$(post "$small")" = 201 ] || { echo "default limit changed: 2 KB gave $(post "$small")"; exit 1; }
echo ok
