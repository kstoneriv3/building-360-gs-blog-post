#!/bin/sh
# Puts the optical flow headers where x5splat looks for them, then runs the command.
if ! mkdir -p "$X5SPLAT_CACHE" 2>/dev/null || [ ! -w "$X5SPLAT_CACHE" ]; then
  echo "The folder mounted at /cache cannot be written by user $(id -u). Make it first, as in docker/README.md" >&2; exit 1
fi
[ -e "$X5SPLAT_CACHE/optical-flow-headers/nvOpticalFlowCuda.h" ] || cp -r /opt/headers/optical-flow-headers "$X5SPLAT_CACHE/"
exec "$@"
