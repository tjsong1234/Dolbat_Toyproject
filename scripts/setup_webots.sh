#!/usr/bin/env bash
# Install Cyberbotics' Jammy R2025a package only when it is missing.
set -euo pipefail
source /etc/os-release
[[ ${ID:-} == ubuntu && ${VERSION_ID:-} == 22.04 && $(dpkg --print-architecture) == amd64 ]] || {
  echo 'Webots installer requires Ubuntu 22.04 amd64.' >&2
  exit 1
}
webots_dir="${WEBOTS_HOME:-/usr/local/webots}"
if [[ -x "$webots_dir/webots" ]]; then
  if [[ -f "$webots_dir/resources/version.txt" ]] && grep -q '^R2025a\b' "$webots_dir/resources/version.txt"; then exit 0; fi
  if [[ "$webots_dir" == /usr/local/webots && $(dpkg-query -W -f='${Version}' webots 2>/dev/null || :) == 2025a ]]; then exit 0; fi
  echo "Expected Webots R2025a in $webots_dir. Set WEBOTS_HOME to an R2025a installation." >&2
  exit 1
fi
[[ "$webots_dir" == /usr/local/webots ]] || { echo "Missing $webots_dir/webots" >&2; exit 1; }
priv=()
if [[ $EUID != 0 ]]; then priv=(sudo); fi
dir=$(mktemp -d)
trap 'rm -f -- "$dir/webots.deb"; rmdir -- "$dir"' EXIT
/usr/bin/python3 - "$dir/webots.deb" <<'PY'
import sys
from urllib.request import urlretrieve
urlretrieve("https://github.com/cyberbotics/webots/releases/download/R2025a/webots_2025a_amd64.deb", sys.argv[1])
PY
echo "6253d58c9b625a83ed7b62cd85a640fd0542d441c48d633a60932208b40b0657  $dir/webots.deb" | sha256sum -c -
"${priv[@]}" apt-get update
"${priv[@]}" apt-get install -y --no-install-recommends "$dir/webots.deb"
