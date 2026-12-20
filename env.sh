# Usage:  source env.sh    (re-run when the token expires)
# Sets the RUA cloud URL/robot and a short-lived token. No secrets stored here.
export RUA_API_URL=https://api.hebbianrobotics.com/
export RUA_ROBOT=b427f13b-ccc8-451c-8ef2-3902298912d2
export RUA_API_TOKEN="$(rua auth token --api-url "$RUA_API_URL" | python3 -c 'import json,sys;print(json.load(sys.stdin)["access_token"])')"
[ -n "$OPENAI_API_KEY" ] || echo "warning: OPENAI_API_KEY is not set" >&2
