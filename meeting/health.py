"""Optional macOS power-management readings. Never infer a temperature."""

import platform
import re
import subprocess


def speed_limit():
    if platform.system() != "Darwin":
        return None
    try:
        result = subprocess.run(
            ["/usr/bin/pmset", "-g", "therm"],
            capture_output=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = re.search(rb"CPU_Speed_Limit\s*=\s*(\d+)", result.stdout)
    return int(match[1]) if match else None
