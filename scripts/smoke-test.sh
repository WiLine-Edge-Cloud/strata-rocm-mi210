#!/usr/bin/env bash
# Quick end-to-end check of a running server: health, model list, one streamed answer with speed.
#   scripts/smoke-test.sh [base-url]          default http://127.0.0.1:8080
set -euo pipefail
cd "$(dirname "$0")/.."

URL="${1:-http://127.0.0.1:8080}"
KEY="$(cat "${API_KEY_FILE:-secrets/api-key}")"
auth=(-H "Authorization: Bearer $KEY")

echo "1. health";  curl -fsS "$URL/health"; echo
echo "2. models";  model=$(curl -fsS "${auth[@]}" "$URL/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])'); echo "   $model"
echo "3. chat (streamed, no thinking)"
python3 - "$URL" "$KEY" "$model" <<'PY'
import json, sys, time, urllib.request
url, key, model = sys.argv[1:]
body = {"model": model, "stream": True, "max_tokens": 256, "temperature": 0,
        "reasoning_effort": "none",
        "messages": [{"role": "user", "content": "Write three sentences about the AMD Instinct MI210."}]}
req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                             {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
t0 = time.time(); first = None; n = 0; text = []
with urllib.request.urlopen(req, timeout=600) as r:
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data:") or line == "data: [DONE]":
            continue
        d = json.loads(line[5:])["choices"][0].get("delta", {})
        piece = d.get("content") or ""
        if piece:
            first = first or time.time(); n += 1; text.append(piece)
end = time.time()
print("   " + "".join(text).strip().replace("\n", " ")[:400])
if first and n > 1:
    print(f"   first token {first - t0:.2f}s, {n} chunks, {(n - 1) / (end - first):.1f} chunks/s")
print("SMOKE-TEST-OK" if n else "SMOKE-TEST-FAILED: no text")
sys.exit(0 if n else 1)
PY
