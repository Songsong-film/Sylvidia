#!/bin/sh
# Sylvidia @LABEL@ installer for DaVinci Resolve on Linux. The plug-in is appended to this script.
set -eu
name=Sylvidia.ofx.bundle
dir=/usr/OFX/Plugins
action=install

say() { case "${LC_ALL:-${LC_MESSAGES:-${LANG:-}}}" in ko*) printf '%s\n' "$2" ;; *) printf '%s\n' "$1" ;; esac; }
fail() { say "$1" "$2" >&2; exit 1; }
usage() {
    say "Sylvidia @LABEL@
Usage: sh $(basename "$0") [--uninstall] [--dir FOLDER]
  --uninstall    remove the plug-in
  --dir FOLDER   OFX plug-in folder, $dir if left out" "Sylvidia @LABEL@
사용법: sh $(basename "$0") [--uninstall] [--dir 폴더]
  --uninstall    플러그인을 지웁니다
  --dir 폴더     OFX 플러그인 폴더. 지정하지 않으면 $dir"
}

self=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
args=
while [ $# -gt 0 ]; do
    case $1 in
    --uninstall) action=uninstall; args="$args --uninstall" ;;
    --dir) [ $# -gt 1 ] || fail "--dir needs a folder" "--dir 뒤에 폴더를 적으세요"; dir=$2; shift ;;
    -h | --help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
    esac
    shift
done
case $dir in /*) ;; *) fail "--dir needs an absolute path" "--dir에는 /로 시작하는 전체 경로를 적으세요" ;; esac

# ask for administrator rights only when the folder needs them
probe=$dir
while [ ! -e "$probe" ]; do probe=$(dirname "$probe"); done
if [ ! -w "$probe" ] && [ "$(id -u)" != 0 ]; then
    command -v sudo > /dev/null || fail "Run this as root." "root로 실행하세요."
    say "Administrator rights are needed for $dir." "$dir에 쓰려면 관리자 권한이 필요합니다."
    exec sudo LANG="${LANG:-}" sh "$self" $args --dir "$dir"
fi

if [ $action = uninstall ]; then
    [ -d "$dir/$name" ] || fail "Sylvidia is not installed in $dir." "$dir에 Sylvidia가 없습니다."
    rm -rf "${dir:?}/$name"
    say "Sylvidia was removed. Analyzed scenes are still in ~/.cache/Sylvidia." "Sylvidia를 지웠습니다. 장면 분석 결과는 ~/.cache/Sylvidia에 남아 있습니다."
    exit 0
fi

[ "$(uname -m)" = x86_64 ] || fail "Sylvidia needs a 64-bit Intel or AMD processor." "Sylvidia는 64비트 Intel/AMD 컴퓨터에서만 쓸 수 있습니다."
say "Checking the download..." "받은 파일을 확인하는 중..."
sum=$(tail -n +@PAYLOAD_LINE@ "$self" | sha256sum | cut -d' ' -f1)
[ "$sum" = @SHA256@ ] || fail "The file is damaged. Download it again." "파일이 손상되었습니다. 다시 받으세요."

mkdir -p "$dir"
tmp=$(mktemp -d "$dir/.sylvidia.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
trap 'exit 1' HUP INT TERM
say "Installing into $dir..." "$dir에 설치하는 중..."
tail -n +@PAYLOAD_LINE@ "$self" | tar -C "$tmp" --no-same-owner -xzf -
[ -f "$tmp/$name/Contents/Linux-x86-64/Sylvidia.ofx" ] || fail "Unpacking failed." "압축을 풀지 못했습니다."
chmod -R u=rwX,go=rX "$tmp/$name"
cuda=
[ ! -e "$dir/$name/Contents/Resources/runtime/linux-x64/libonnxruntime_providers_cuda.so" ] || cuda=1
# the old version is only given up once the new one is complete; a running Resolve keeps its open files
if [ -e "$dir/$name" ]; then mv "$dir/$name" "$tmp/old"; fi
mv "$tmp/$name" "$dir/$name" || { [ ! -e "$tmp/old" ] || mv "$tmp/old" "$dir/$name"; exit 1; }
say "Sylvidia @LABEL@ is installed. Restart DaVinci Resolve." "Sylvidia @LABEL@를 설치했습니다. DaVinci Resolve를 다시 시작하세요."
[ -z "$cuda" ] || say "The optional CUDA depth libraries were removed with the old version. Run add_cuda_depth.py again to keep using them." \
    "따로 추가했던 CUDA 깊이 추정 라이브러리는 이전 버전과 함께 지워졌습니다. 계속 쓰려면 add_cuda_depth.py를 다시 실행하세요."
exit 0
