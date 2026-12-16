#!/usr/bin/env bash
# Download the public Synthea COVID-19 10k CSV export (Walonoski et al., 2020; ~57 MB) into data/raw.
# Source: https://github.com/synthetichealth/synthea-sample-data (also served at
# https://synthea.mitre.org/downloads).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw && cd data/raw
TMP=$(mktemp -d)
git clone --filter=blob:none --no-checkout --depth 1 https://github.com/synthetichealth/synthea-sample-data.git "$TMP/ssd"
git -C "$TMP/ssd" checkout HEAD -- downloads/10k_synthea_covid19_csv.zip
TABLES="patients encounters conditions medications procedures immunizations payers"
unzip -o -q "$TMP/ssd/downloads/10k_synthea_covid19_csv.zip" $(for t in $TABLES; do echo "10k_synthea_covid19_csv/$t.csv"; done)
rm -rf "$TMP"
echo "Raw tables in $(pwd)"
