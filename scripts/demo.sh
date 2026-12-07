#!/usr/bin/env bash
# Load the sample reviews and ask for insights and a reply draft (needs the API running on :8000).
set -euo pipefail
API=${API:-http://localhost:8000}
# Demo keys, the same ones docker-compose.yml passes to the API. Never use these outside a local demo.
CAFE_KEY=${CAFE_KEY:-demo-cafe-aurora-key-not-secret}
HOTEL_KEY=${HOTEL_KEY:-demo-hotel-mar-key-not-secret}
key() { if [ "$1" = cafe-aurora ]; then echo "$CAFE_KEY"; else echo "$HOTEL_KEY"; fi; }
for tenant in cafe-aurora hotel-mar; do
  python3 -c "import json,sys; print(json.dumps([json.loads(l) for l in open('data/reviews.jsonl') if json.loads(l)['tenant_id']==sys.argv[1]]))" "$tenant" \
    | curl -s -X POST "$API/tenants/$tenant/reviews" -H 'content-type: application/json' -H "X-API-Key: $(key "$tenant")" -d @- ; echo
done
curl -s -X POST "$API/tenants/cafe-aurora/insights" -H "X-API-Key: $CAFE_KEY" | python3 -m json.tool
curl -s -X POST "$API/tenants/cafe-aurora/reviews/cafe-005/reply" -H "X-API-Key: $CAFE_KEY" | python3 -m json.tool
echo "Another tenant's key is refused:"
curl -s -o /dev/null -w "%{http_code}\n" "$API/tenants/cafe-aurora/search?q=parking" -H "X-API-Key: $HOTEL_KEY"
