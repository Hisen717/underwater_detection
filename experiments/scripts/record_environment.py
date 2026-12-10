#!/usr/bin/env python3
import json
import platform
import subprocess
import sys
from pathlib import Path


WORK = Path(".")
OUT = WORK / "experiments" / "artifacts" / "environment"
OUT.mkdir(parents=True, exist_ok=True)


def run(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:
        return f"ERROR: {exc}"


def version(modname):
    try:
        mod = __import__(modname)
        return getattr(mod, "__version__", "unknown")
    except Exception as exc:
        return f"missing: {exc}"


def main():
    env = {
        "python": sys.version,
        "platform": platform.platform(),
        "nvidia_smi_L": run("nvidia-smi -L"),
        "nvidia_smi_query": run(
            "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader"
        ),
        "torch": version("torch"),
        "torchvision": version("torchvision"),
        "ultralytics": version("ultralytics"),
        "opencv": version("cv2"),
        "scipy": version("scipy"),
        "pandas": version("pandas"),
    }
    try:
        import torch

        env["torch_cuda"] = torch.version.cuda
        env["cuda_available"] = torch.cuda.is_available()
        env["cuda_device_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception as exc:
        env["torch_cuda_error"] = str(exc)
    out = OUT / "environment.json"
    json.dump(env, out.open("w"), indent=2)
    print(json.dumps(env, indent=2))
    print(f"saved={out}")


if __name__ == "__main__":
    main()
