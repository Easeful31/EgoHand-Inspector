#!/usr/bin/env bash
# Read-only checks against an already running deployment.
set -euo pipefail
api_port="${EGOHAND_API_PORT:-18080}"
ui_port="${EGOHAND_WORKBENCH_PORT:-18502}"
for port in "$api_port" "$ui_port"; do
  [[ "$port" =~ ^[0-9]{1,5}$ ]] && (( 10#$port >= 1 && 10#$port <= 65535 )) || {
    echo "Invalid port: $port" >&2
    exit 2
  }
done
api="http://127.0.0.1:$api_port"
ui="http://127.0.0.1:$ui_port"
curl -fsS --max-time 10 "$api/health" | python -c 'import json,sys; assert json.load(sys.stdin)["status"] == "ok"'
echo "API healthy"
[[ "$(curl -fsS --max-time 10 "$ui/_stcore/health")" == "ok" ]]
echo "Streamlit healthy"
curl -fsS --max-time 30 "$api/retrieve" -H 'Content-Type: application/json' \
  -d '{"query":"开盖 Lego 手腕偏移","mode":"lexical"}' | python -c '
import json, sys
r = json.load(sys.stdin)
assert r["mode"] == "lexical" and r["hits"]
assert all("source" in h for h in r["hits"])
print(len(r["hits"]), "evidence records")
'
page="$(curl -fsS --max-time 10 "$api/review/")"
[[ "$page" == *'id="search"'* ]]
curl -fsS --max-time 10 "$api/review/report.mjs" >/dev/null
echo "Evidence browser available"
