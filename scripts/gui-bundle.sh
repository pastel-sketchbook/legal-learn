#!/usr/bin/env bash
# Package dist/LegalChat.app: release binary, icon, bundled fonts.
#
# Usage: scripts/gui-bundle.sh [version]
# Expects target/release/chat-gui and crates/chat-gui/assets/{LegalChat.icns,fonts}
# to already exist (task gui:bundle builds them first).
set -euo pipefail

VERSION="${1:-$(cat VERSION)}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP="$ROOT/dist/LegalChat.app"

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources/Fonts"

cp "$ROOT/target/release/chat-gui" "$APP/Contents/MacOS/LegalChat"
cp "$ROOT/crates/chat-gui/assets/LegalChat.icns" "$APP/Contents/Resources/"
cp "$ROOT/crates/chat-core/assets/retrieval.ron" "$APP/Contents/Resources/"
cp "$ROOT/crates/chat-gui/assets/fonts/"*.ttf "$APP/Contents/Resources/Fonts/"
sed "s/{{VERSION}}/$VERSION/g" "$ROOT/crates/chat-gui/bundle/Info.plist" \
  > "$APP/Contents/Info.plist"
printf 'APPL????' > "$APP/Contents/PkgInfo"

echo "Bundled $APP (v$VERSION)"
