#!/usr/bin/env sh
# Vendor the Kitten TTS port at one commit: sh scripts/update-kitten.sh <commit>
# Copies its dist/ and assets/ to vendor/kitten-tts-web-<commit>/ (a new folder per commit, because
# vendor/ is served as immutable), points index.html at it, and writes one voice pack per Kitten voice
# in index.html to voices/kitten-<model>-<voice>.npz (needs Python with numpy).
set -e
rev=$(echo "${1:?usage: sh scripts/update-kitten.sh <commit>}" | cut -c1-7)
root=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git clone -q https://github.com/red40maxxer/kitten-tts-web "$tmp/src"
git -C "$tmp/src" checkout -q "$1"

rm -rf "$root"/vendor/kitten-tts-web-*
dest="$root/vendor/kitten-tts-web-$rev"
mkdir -p "$dest"
cp -r "$tmp/src/dist" "$tmp/src/assets" "$tmp/src/licenses" "$tmp/src/LICENSE" "$tmp/src/NOTICE" "$dest/"
find "$dest/dist" -name '*.d.ts' -delete
printf 'kitten-tts-web (unofficial browser port of KittenML Kitten TTS 2): dist/ and assets/ of\ngithub.com/red40maxxer/kitten-tts-web at commit %s. Update: sh scripts/update-kitten.sh <commit>\n' "$(git -C "$tmp/src" rev-parse HEAD)" > "$dest/README.txt"
sed -i "s#vendor/kitten-tts-web-[^/]*/#vendor/kitten-tts-web-$rev/#" "$root/index.html"

grep -o 'value="kitten:[a-z]*:[A-Za-z]*"' "$root/index.html" | cut -d'"' -f2 | while IFS=: read -r _ model name; do
  voice=$(echo "$name" | tr 'A-Z' 'a-z')
  out="$root/voices/kitten-$model-$voice.npz"
  [ -f "$out" ] || python "$tmp/src/scripts/voice_pack.py" "$model" "$out" "$voice"
done
echo "vendored kitten-tts-web $rev"
