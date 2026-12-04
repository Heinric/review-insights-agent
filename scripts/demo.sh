#!/usr/bin/env bash
# Load the sample reviews and ask for insights and a reply draft (needs the API running on :8000).
set -euo pipefail
API=${API:-http://localhost:8000}
for tenant in cafe-aurora hotel-mar; do
  python3 -c "import json,sys; print(json.dumps([json.loads(l) for l in open('data/reviews.jsonl') if json.loads(l)['tenant_id']==sys.argv[1]]))" "$tenant" \
    | curl -s -X POST "$API/tenants/$tenant/reviews" -H 'content-type: application/json' -d @- ; echo
done
curl -s -X POST "$API/tenants/cafe-aurora/insights" | python3 -m json.tool
curl -s -X POST "$API/tenants/cafe-aurora/reviews/cafe-005/reply" | python3 -m json.tool
