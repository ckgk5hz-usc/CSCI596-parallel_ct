#!/usr/bin/env python3
"""Read-only hardware check. Run on an allocated compute/GPU node."""
import json
import os
import platform
import shutil
import subprocess

result = {"platform":platform.platform(), "cpu_count":os.cpu_count(), "tools":{}}
for command in ["g++", "nvcc", "nvidia-smi"]:
    path = shutil.which(command)
    item = {"path":path, "available":path is not None}
    if path:
        arguments = ([command,"--query-gpu=name,memory.total,driver_version","--format=csv,noheader"]
                     if command=="nvidia-smi" else [command,"--version"])
        completed = subprocess.run(arguments,capture_output=True,text=True,timeout=15)
        item.update({"exit_code":completed.returncode,
                     "output":completed.stdout.strip() if completed.returncode==0 else completed.stderr.strip()})
    result["tools"][command] = item
print(json.dumps(result,indent=2))
