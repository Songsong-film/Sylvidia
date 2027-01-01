#!/bin/sh
# Packs the bundle into one self-extracting installer: make_run.sh <bundle> <label> <output.run>
set -eu
bundle=$1 label=$2 out=$3
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
tar -C "$(dirname "$bundle")" --owner=0 --group=0 --numeric-owner -cf - "$(basename "$bundle")" | gzip -9 > "$tmp/payload"
sum=$(sha256sum "$tmp/payload" | cut -d' ' -f1)
lines=$(($(wc -l < "$here/header.sh") + 1))
sed -e "s/@LABEL@/$label/g" -e "s/@SHA256@/$sum/" -e "s/@PAYLOAD_LINE@/$lines/g" "$here/header.sh" > "$tmp/run"
cat "$tmp/payload" >> "$tmp/run"
chmod 755 "$tmp/run"
mkdir -p "$(dirname "$out")"
mv "$tmp/run" "$out"
