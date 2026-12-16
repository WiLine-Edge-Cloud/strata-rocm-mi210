#!/usr/bin/env bash
# First-time setup: .env from the example, a random API key, the data folders.
#   scripts/init.sh
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -f .env ]; then
  cp .env.example .env
  echo "created .env from .env.example: review GPU_RENDER, RENDER_GID and COMPOSE_PROFILES"
else
  echo ".env exists, left as it is"
fi

mkdir -p secrets models data
chmod 700 secrets
if [ ! -s secrets/api-key ]; then
  (umask 077; openssl rand -hex 32 > secrets/api-key)
  echo "created secrets/api-key (clients send it as: Authorization: Bearer <key>)"
else
  echo "secrets/api-key exists, left as it is"
fi

gid="$(getent group render | cut -d: -f3 || true)"
[ -n "$gid" ] && echo "this host's render group id is $gid (RENDER_GID in .env)"
echo "MI210 render nodes:"
found=0
for link in /dev/dri/by-path/*-render; do
  [ -e "$link" ] || continue
  echo "  $(basename "$link") -> $(readlink -f "$link")"; found=1
done
[ "$found" = 1 ] || echo "  none found"
