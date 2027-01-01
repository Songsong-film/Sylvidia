#!/bin/sh
# Installs, updates and removes the plug-in: test.sh <installer.run> <bundle> <ofxhost>
set -eu
run=$1 bundle=$2 host=$3
t=$(mktemp -d)
trap 'rm -rf "$t"' EXIT
dir="$t/OFX plug-ins" so=Contents/Linux-x86-64/Sylvidia.ofx
ok() { echo "ok   $1"; }
bad() { echo "FAIL $1"; exit 1; }
sh "$run" --dir "$dir"
diff -r "$bundle" "$dir/Sylvidia.ofx.bundle" && ok "the installed files are the built ones" || bad "contents differ"
"$host" "$dir/Sylvidia.ofx.bundle/$so" --external --frame 1 --out "$t/a.ppm" > "$t/log" 2>&1 && ok "the installed plug-in renders" || { cat "$t/log"; bad "render"; }
touch "$dir/Sylvidia.ofx.bundle/left-over"
LANG=ko_KR.UTF-8 sh "$run" --dir "$dir"
[ ! -e "$dir/Sylvidia.ofx.bundle/left-over" ] && diff -r "$bundle" "$dir/Sylvidia.ofx.bundle" && ok "an update replaces the old version" || bad "update"
head -c 1000000 "$run" > "$t/short.run"
if sh "$t/short.run" --dir "$dir" 2> /dev/null; then bad "a damaged file was accepted"; fi
[ -e "$dir/Sylvidia.ofx.bundle/$so" ] && ok "a damaged file is refused and changes nothing" || bad "old version lost"
sh "$run" --uninstall --dir "$dir"
[ -z "$(ls -A "$dir")" ] && ok "uninstalling leaves nothing behind" || bad "files left"
