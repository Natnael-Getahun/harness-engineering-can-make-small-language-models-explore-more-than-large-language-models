#!/usr/bin/env bash
# Download the full 301 MB results database with raw CLI transcripts and
# execution stdout/stderr. The shipped data/axum_research.db (42 MB) has
# everything the notebook and verify_reproduction.py need. This script is
# only for re-extraction or raw-transcript inspection.
#
# Usage:
#   bash scripts/download_full_db.sh
#
# The file lands at data/axum_research_full.db so it does not overwrite the
# slim shipped copy.
set -euo pipefail
cd "$(dirname "$0")/.."

DEST="data/axum_research_full.db"

if [ -f "$DEST" ]; then
    echo "$DEST already exists, skipping."
    exit 0
fi

URL="${FULL_DB_URL:-}"

if [ -z "$URL" ]; then
    echo "Set FULL_DB_URL to the download URL for the full database."
    echo "Example:"
    echo "  export FULL_DB_URL='https://github.com/<user>/<repo>/releases/download/v1/axum_research_full.db'"
    echo "  bash scripts/download_full_db.sh"
    exit 1
fi

echo "Downloading $DEST (301 MB)..."
curl -fSL "$URL" -o "$DEST"

python3 -c "
import sqlite3, sys
conn = sqlite3.connect('$DEST')
tables = conn.execute('SELECT count(*) FROM sqlite_master WHERE type=\"table\"').fetchone()[0]
ct = conn.execute('SELECT count(*) FROM cli_transcripts').fetchone()[0]
print(f'  {tables} tables, {ct} cli_transcript rows')
if tables < 8 or ct == 0:
    print('  WARNING: file looks incomplete')
    sys.exit(1)
print('  OK')
"

echo "Done. Full database at $DEST"