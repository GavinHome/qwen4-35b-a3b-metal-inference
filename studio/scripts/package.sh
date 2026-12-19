#!/bin/bash
# Builds the Release app with the engine inside the bundle and zips it.
#
#   studio/scripts/package.sh [--build-engine] [--skip-zip]
#
# The engine is copied from metal4_engine/build/qwen4-metal4. It is built
# only when missing or when --build-engine is given.
set -euo pipefail

STUDIO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
ROOT_DIR="$(cd "$STUDIO_DIR/.." && pwd)"
ENGINE="$ROOT_DIR/metal4_engine/build/qwen4-metal4"
BUILD_DIR="$STUDIO_DIR/.build/package"
DIST_DIR="$STUDIO_DIR/dist"
APP_NAME="Qwen4MetalStudio"

BUILD_ENGINE=0
MAKE_ZIP=1
for arg in "$@"; do
  case "$arg" in
    --build-engine) BUILD_ENGINE=1 ;;
    --skip-zip) MAKE_ZIP=0 ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done

# CMake from cmake.org is not on PATH by default on macOS.
CMAKE="$(command -v cmake || true)"
[ -z "$CMAKE" ] && [ -x /Applications/CMake.app/Contents/bin/cmake ] && CMAKE=/Applications/CMake.app/Contents/bin/cmake
if [ "$BUILD_ENGINE" = 1 ] || [ ! -x "$ENGINE" ]; then
  [ -z "$CMAKE" ] && { echo "cmake is required to build the engine" >&2; exit 1; }
  echo "==> Building the engine (Release)"
  "$CMAKE" -S "$ROOT_DIR/metal4_engine" -B "$ROOT_DIR/metal4_engine/build" -DCMAKE_BUILD_TYPE=Release
  "$CMAKE" --build "$ROOT_DIR/metal4_engine/build" -j --target qwen4-metal4
fi
[ -x "$ENGINE" ] || { echo "Engine not found at $ENGINE" >&2; exit 1; }

echo "==> Building $APP_NAME (Release)"
xcodebuild -project "$STUDIO_DIR/Qwen4MetalStudio.xcodeproj" -scheme "$APP_NAME" \
  -configuration Release -derivedDataPath "$BUILD_DIR" build >/dev/null

APP="$BUILD_DIR/Build/Products/Release/$APP_NAME.app"
[ -d "$APP" ] || { echo "App not found at $APP" >&2; exit 1; }

echo "==> Embedding the engine"
rm -rf "$APP/Contents/Resources/engine"
mkdir -p "$APP/Contents/Resources/engine"
cp "$ENGINE" "$APP/Contents/Resources/engine/qwen4-metal4"
chmod 755 "$APP/Contents/Resources/engine/qwen4-metal4"
# The nested executable must be covered by the app signature. This is an
# ad-hoc signature: Gatekeeper still asks the user to confirm the first open.
codesign --force --deep --sign - "$APP"
codesign --verify --deep --strict "$APP"

rm -rf "$DIST_DIR"
mkdir -p "$DIST_DIR"
VERSION="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$APP/Contents/Info.plist" 2>/dev/null || echo dev)"
if [ "$MAKE_ZIP" = 1 ]; then
  ZIP="$DIST_DIR/$APP_NAME-$VERSION-macos-arm64.zip"
  ditto -c -k --keepParent "$APP" "$ZIP"
  echo "==> $ZIP"
else
  ditto "$APP" "$DIST_DIR/$APP_NAME.app"
  echo "==> $DIST_DIR/$APP_NAME.app"
fi
du -sh "$APP" | awk '{print "App size:", $1}'
