#!/usr/bin/env bash
# Download NASA IMS bearing + C-MAPSS turbofan datasets.
# Sources are public NASA Open Data repositories.
set -euo pipefail

DATA_DIR="${PDM_DATA_DIR:-data/raw}"
mkdir -p "$DATA_DIR/ims" "$DATA_DIR/cmapss"

echo ">> NASA IMS Bearing Dataset"
echo "   Visit: https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/"
echo "   Download IMS.7z and extract test folders into: $DATA_DIR/ims/{1st_test,2nd_test,3rd_test}"

echo ">> NASA C-MAPSS Turbofan Dataset"
CMAPSS_URL="https://data.nasa.gov/download/ff5v-kuh6/application%2Fzip"
if command -v curl >/dev/null 2>&1; then
  echo "   Fetching C-MAPSS archive..."
  curl -L -o "$DATA_DIR/cmapss.zip" "$CMAPSS_URL" || echo "   (manual download required if URL changed)"
  if [ -f "$DATA_DIR/cmapss.zip" ]; then
    (cd "$DATA_DIR/cmapss" && unzip -o ../cmapss.zip) || true
  fi
fi

echo ">> Done. Raw data under: $DATA_DIR"
