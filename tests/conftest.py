"""The tests start their stages directly, also where the user has set commands to start them through a queue."""

import os

for name in ("X5SPLAT_CPU_PREFIX", "X5SPLAT_GPU_PREFIX"):
    os.environ.pop(name, None)
