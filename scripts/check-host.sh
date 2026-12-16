#!/usr/bin/env bash
# Is this machine ready to run the image? Read-only.
#   scripts/check-host.sh
set -uo pipefail

ok=0; warn=0; fail=0
pass() { echo "  OK    $*"; ok=$((ok + 1)); }
wrn()  { echo "  WARN  $*"; warn=$((warn + 1)); }
bad()  { echo "  FAIL  $*"; fail=$((fail + 1)); }

echo "GPU"
if [ -e /dev/kfd ]; then pass "/dev/kfd present (amdgpu kernel driver loaded)"; else bad "/dev/kfd missing: install/load the amdgpu driver"; fi
n=0
for f in /sys/class/kfd/kfd/topology/nodes/*/properties; do
  ver=$(awk '/gfx_target_version/ {print $2}' "$f" 2>/dev/null)
  # gfx90a reports 90010.
  [ "$ver" = 90010 ] && n=$((n + 1))
done
if [ "$n" -gt 0 ]; then pass "$n gfx90a (MI200-series) GPU(s) found"; else bad "no gfx90a GPU found in the KFD topology"; fi
for card in /sys/class/drm/card*/device/mem_info_vram_total; do
  [ -f "$card" ] || continue
  total=$(( $(cat "$card") / 1048576 ))
  used=$(( $(cat "${card%total}used") / 1048576 ))
  echo "        $(basename "$(dirname "$(dirname "$card")")"): ${used} of ${total} MiB in use"
done

echo "Host"
mem=$(awk '/MemTotal/ {printf "%d", $2/1048576}' /proc/meminfo)
if [ "$mem" -ge 60 ]; then pass "${mem} GiB RAM"; else wrn "${mem} GiB RAM: Qwen's embedding table alone is 27 GiB"; fi
avail=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
if [ "$avail" -ge 120 ]; then pass "${avail} GiB free disk here"; else wrn "${avail} GiB free disk: models + image need about 120 GiB"; fi

echo "Docker"
if command -v docker >/dev/null; then
  pass "docker $(docker version --format '{{.Server.Version}}' 2>/dev/null || echo '(daemon not reachable)')"
  if docker compose version >/dev/null 2>&1; then pass "docker compose plugin"; else bad "docker compose plugin missing"; fi
else
  bad "docker not installed"
fi

echo "Files"
if [ -f .env ]; then pass ".env present"; else wrn ".env missing: run scripts/init.sh"; fi
if [ -s secrets/api-key ]; then pass "API key present"; else wrn "secrets/api-key missing: run scripts/init.sh"; fi

echo
echo "result: $ok ok, $warn warnings, $fail failures"
[ "$fail" -eq 0 ]
