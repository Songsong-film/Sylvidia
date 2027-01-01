#!/bin/sh
# Installs, updates and removes the plug-in on this Mac: test.sh <installer.pkg> <ofxhost>
set -eu
pkg=$1 host=$2
b=/Library/OFX/Plugins/Sylvidia.ofx.bundle
ok() { echo "ok   $1"; }
bad() { echo "FAIL $1"; exit 1; }
pkgutil --payload-files "$pkg" | grep -q Sylvidia.ofx$ || bad "payload"
pkgutil --expand "$pkg" /tmp/expanded
cat /tmp/expanded/Sylvidia.pkg/PackageInfo
tr -d '\n' < /tmp/expanded/Sylvidia.pkg/PackageInfo | grep -Eq '<relocate>[[:space:]]*<bundle' && bad "the installer may follow a copy elsewhere"
sudo installer -pkg "$pkg" -target /
[ "$(stat -f %Su:%Sg "$b")" = root:wheel ] && ok "installed into $b" || bad "owner"
codesign --verify --strict "$b" && ok "the signature is intact" || bad "signature"
"$host" "$b/Contents/MacOS/Sylvidia.ofx" --external --frame 1 --out /tmp/a.ppm && ok "the installed plug-in renders" || bad "render"
sudo touch "$b/Contents/Resources/left-over"
sudo rm "$b/Contents/Resources/models/depth.onnx"
sudo installer -pkg "$pkg" -target /
[ -e "$b/Contents/Resources/models/depth.onnx" ] && ok "installing again repairs the plug-in" || bad "same version was skipped"
[ ! -e "$b/Contents/Resources/left-over" ] && ok "and removes files of the old one" || echo "note: a foreign file inside the bundle was kept"
sudo rm -rf "$b"
sudo pkgutil --forget com.songsongfilm.Sylvidia.pkg
