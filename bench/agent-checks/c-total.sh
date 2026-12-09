#!/usr/bin/env bash
# kv_total_length: declared in the header, the sum of value lengths, 0 when empty.
set -u
make -s test >/dev/null 2>&1 || { echo "tests fail"; exit 1; }
grep -q "kv_total_length" include/kvstore.h || { echo "not declared in include/kvstore.h"; exit 1; }
t=$(mktemp -d)
cat > "$t/check.c" <<'C'
#include <stdio.h>
#include "kvstore.h"
int main(void) {
    kv_store *s = kv_create(4);
    if (kv_total_length(s) != 0) { puts("empty store is not 0"); return 1; }
    kv_set(s, "a", "hello");
    kv_set(s, "b", "");
    kv_set(s, "c", "xyz");
    kv_set(s, "a", "hi");
    size_t n = kv_total_length(s);
    kv_destroy(s);
    if (n != 5) { printf("expected 5, got %zu\n", n); return 1; }
    return 0;
}
C
cc -std=c11 -Iinclude "$t/check.c" src/kvstore.c -o "$t/check" 2>&1 || { echo "does not compile"; exit 1; }
"$t/check" && echo ok
