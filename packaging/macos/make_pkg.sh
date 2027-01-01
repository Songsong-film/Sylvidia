#!/bin/sh
# Builds the macOS installer: make_pkg.sh <bundle> <version> <label> <output.pkg>
# Signs ad hoc, which Apple silicon needs to load the plug-in. SYLVIDIA_SIGN_APP and
# SYLVIDIA_SIGN_PKG may name "Developer ID" identities for the plug-in and the package.
set -eu
bundle=$1 version=$2 label=$3 out=$4
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

mkdir "$tmp/root"
ditto "$bundle" "$tmp/root/Sylvidia.ofx.bundle"
id=${SYLVIDIA_SIGN_APP:--}
[ "$id" = - ] && opt= || opt="--timestamp --options runtime"
for lib in "$tmp/root/Sylvidia.ofx.bundle/Contents/Resources/runtime/macos/"*.dylib; do
    [ ! -e "$lib" ] || codesign --force $opt --sign "$id" "$lib"
done
codesign --force $opt --sign "$id" "$tmp/root/Sylvidia.ofx.bundle"
codesign --verify --strict "$tmp/root/Sylvidia.ofx.bundle"

# Without this the installer follows a copy of the bundle elsewhere on the disk, and skips
# a version that is not newer.
pkgbuild --analyze --root "$tmp/root" "$tmp/parts.plist" > /dev/null
buddy() { /usr/libexec/PlistBuddy -c "$1" "$tmp/parts.plist" > /dev/null 2>&1; }
if buddy "Print :0"; then
    # Which keys --analyze writes depends on the kind of bundle.
    for key in BundleIsRelocatable BundleIsVersionChecked; do
        buddy "Delete :0:$key" || true
        /usr/libexec/PlistBuddy -c "Add :0:$key bool false" "$tmp/parts.plist"
    done
fi
cat "$tmp/parts.plist"
pkgbuild --root "$tmp/root" --component-plist "$tmp/parts.plist" --identifier com.songsongfilm.Sylvidia.pkg --version "$version" \
    --install-location /Library/OFX/Plugins --ownership recommended "$tmp/Sylvidia.pkg"

cp -R "$here/en.lproj" "$here/ko.lproj" "$tmp/"
mkdir "$tmp/res" && mv "$tmp/en.lproj" "$tmp/ko.lproj" "$tmp/res/"
sed "s/@LABEL@/$label/g" "$here/distribution.xml" > "$tmp/distribution.xml"
mkdir -p "$(dirname "$out")"
if [ -n "${SYLVIDIA_SIGN_PKG:-}" ]; then set -- --sign "$SYLVIDIA_SIGN_PKG"; else set --; fi
productbuild --distribution "$tmp/distribution.xml" --resources "$tmp/res" --package-path "$tmp" "$@" "$out"
