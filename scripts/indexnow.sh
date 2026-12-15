#!/usr/bin/env bash
# Tell IndexNow search engines (Bing, Yandex, Seznam, ...) to recrawl the site.
# Usage: scripts/indexnow.sh            submit every URL in the live sitemap
#        scripts/indexnow.sh URL ...    submit only the given URLs
# Run it after a push, once GitHub Pages has deployed.
set -euo pipefail
SITE="$(cd "$(dirname "$0")/.." && pwd)"
HOST="luumsk.github.io"
KEY_FILE="$(ls "$SITE"/*.txt | grep -E '/[0-9a-f]{32}\.txt$' | head -1)"
KEY="$(cat "$KEY_FILE")"
if [ $# -gt 0 ]; then
  URLS=("$@")
else
  URLS=($(curl -fsSL -m 30 "https://$HOST/sitemap.xml" | grep -o '<loc>[^<]*</loc>' | sed 's/<[^>]*>//g'))
fi
LIST=$(printf '"%s",' "${URLS[@]}"); LIST="[${LIST%,}]"
BODY="{\"host\":\"$HOST\",\"key\":\"$KEY\",\"keyLocation\":\"https://$HOST/$KEY.txt\",\"urlList\":$LIST}"
CODE=$(curl -s -m 60 -o /dev/null -w '%{http_code}' -X POST "https://api.indexnow.org/indexnow" \
  -H 'Content-Type: application/json; charset=utf-8' --data "$BODY")
echo "Submitted ${#URLS[@]} URLs to IndexNow: HTTP $CODE (200/202 = accepted)"
