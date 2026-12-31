#!/bin/sh
# Tries docker_env.sh on imitated PCs. Needs no graphics card, and leaves the .env of this folder alone.
set -eu
here=$(cd "$(dirname "$0")" && pwd); t=$(mktemp -d); trap 'rm -rf "$t"' EXIT
mkdir -p "$t/p/tools" "$t/my models"; cp "$here/docker_env.sh" "$t/p/tools/"; cp "$here/../.env.example" "$t/p/"; touch "$t/my models/a \$b.gguf"
bad=0
# pc GIB [VERSION MIB]...: a PC with that much RAM and these chips
pc() {
    rm -rf "$t/pc" "$t/p/.env"; mkdir -p "$t/pc/dev/dri" "$t/pc/proc"; echo "MemTotal: $(($1 * 1048576)) kB" > "$t/pc/proc/meminfo"; shift; i=0
    while [ $# -gt 0 ]; do
        n="$t/pc/sys/class/kfd/kfd/topology/nodes/$i"; mkdir -p "$n/mem_banks/0"; echo "gfx_target_version $1" > "$n/properties"; echo "size_in_bytes $(($2 * 1048576))" > "$n/mem_banks/0/properties"
        touch "$t/pc/dev/kfd" "$t/pc/dev/dri/renderD128"; i=$((i + 1)); shift 2
    done
}
run() { SYS_ROOT="$t/pc" sh "$t/p/tools/docker_env.sh" "$@" > "$t/out" 2>&1; }
has() { if grep -qxF -- "$2" "$t/p/.env"; then echo "ok   $1: $2"; else echo "BAD  $1: no $2"; cat "$t/out"; bad=1; fi; }
no() { if run; then echo "BAD  $1: no error"; bad=1; elif [ -e "$t/p/.env" ] || ! grep -q "$2" "$t/out"; then echo "BAD  $1"; cat "$t/out"; bad=1; else echo "ok   $1: $(grep PROBLEM "$t/out" | head -n 1)"; fi; }

pc 60 0 65536 110000 24560; run "$t/my models" "a \$b.gguf"
has "RX 7900 XTX" CHIPS=gfx1100; has "64 GB" RAM=42; has "64 GB" MEM_LIMIT=54g; has "user" "PUID=$(id -u)"; has "group" "RENDER_GID=$(id -g)"
has "folder with a space" "MODELS='$t/my models'"; has "file with a \$" "MODEL='a \$b.gguf'"
if [ "$(grep -c '^CHIPS=' "$t/p/.env")" = 1 ] && [ "$(wc -l < "$t/p/.env")" = "$(wc -l < "$t/p/.env.example")" ]; then echo "ok   the rest of the file is as before"; else echo "BAD  the file has other lines"; bad=1; fi
printf 'RAM=20\nCTX=9\n' > "$t/p/.env"; run; has "what was there stays" RAM=20; has "what was there stays" CTX=9; has "what was missing comes" CHIPS=gfx1100
pc 31 100306 512 120001 16304; run; has "graphics in the processor, RX 9070 XT" CHIPS=gfx1201; has "32 GB" RAM=15
pc 125 110501 98304; run; has "processor with large graphics" CHIPS=gfx1151
pc 60 100300 16368; run; has "RX 6800 XT" CHIPS=gfx1030
pc 60 90010 32768; no "too old a card" "gfx90a"
pc 60; no "no driver" "/dev/kfd is missing"
pc 60 0 65536; no "no card" "knows no card"
exit $bad
