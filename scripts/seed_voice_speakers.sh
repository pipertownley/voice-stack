#!/usr/bin/env bash
#
# One-shot migration companion for the voice-identity carve-out.
#
# Copies the *named* speaker rows (id, name, role) from ai-memory's Postgres
# into the speaker-id service, with empty embedding pools — old embeddings
# predate the TitaNet model swap and are deliberately discarded. Preserving
# the UUIDs is what matters: memories/turns/summaries are keyed on them, so
# when a returning user is named again, the label-collision merge lands on
# their original id and old memories reattach.
#
# Usage: scripts/seed_voice_speakers.sh [--drop]
#   --drop  after a successful import, drop the old speakers and
#           voice_embeddings tables from Postgres
#
# Idempotent: the import upserts by id, so re-running is safe.

set -euo pipefail

PGURL="${DATABASE_URL:-postgres://postgres:postgres@localhost:5432/ai_memory}"
SPEAKER_ID_URL="${SPEAKER_ID_URL:-http://localhost:3001}"
DROP_TABLES=false
[ "${1:-}" = "--drop" ] && DROP_TABLES=true

tables_exist=$(psql "$PGURL" -tAc \
  "SELECT EXISTS(SELECT 1 FROM information_schema.tables WHERE table_name = 'speakers')")
if [ "$tables_exist" != "t" ]; then
  echo "no legacy speakers table in Postgres; nothing to seed"
  exit 0
fi

echo "exporting named speakers from $PGURL"
payload=$(psql "$PGURL" -tA -c \
  "SELECT COALESCE(json_agg(json_build_object('id', id, 'name', name, 'role', role)), '[]'::json)
   FROM speakers WHERE name IS NOT NULL")

count=$(echo "$payload" | jq 'length')
echo "found $count named speaker(s)"

if [ "$count" -gt 0 ]; then
  echo "importing into $SPEAKER_ID_URL/admin/import"
  curl -sS -f -X POST "$SPEAKER_ID_URL/admin/import" \
    -H "Content-Type: application/json" \
    -d "$(echo "$payload" | jq '{speakers: .}')" | jq .

  echo "verifying:"
  curl -sS -f "$SPEAKER_ID_URL/speakers" | jq .
fi

if [ "$DROP_TABLES" = true ]; then
  echo "dropping legacy voice tables from Postgres"
  psql "$PGURL" -c "DROP TABLE IF EXISTS voice_embeddings; DROP TABLE IF EXISTS speakers CASCADE;"
  echo "done"
else
  echo
  echo "legacy tables left in place. After verifying, drop them with:"
  echo "  $0 --drop"
fi
