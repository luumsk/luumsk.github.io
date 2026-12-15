#!/usr/bin/env bash
# Rebuild the CV in the LuuCV project and copy it to assets/cv/CV_Luu.pdf.
# Usage: scripts/update_cv.sh [path/to/LuuCV]   (default: ../LuuCV)
set -euo pipefail
SITE="$(cd "$(dirname "$0")/.." && pwd)"
CV_DIR="${1:-$SITE/../LuuCV}"
"$CV_DIR/build.sh"
mkdir -p "$SITE/assets/cv"
cp "$CV_DIR/CV_Luu.pdf" "$SITE/assets/cv/CV_Luu.pdf"
echo "Updated $SITE/assets/cv/CV_Luu.pdf"
