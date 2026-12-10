#!/usr/bin/env python3
import os
import sys
from pathlib import Path

WORK = Path(os.environ.get("UNDERWATER_WORK", ".")).resolve()
sys.path.insert(0, str(WORK / "experiments" / "scripts"))

from ultralytics import YOLO
import run_revision_suite as suite


def main():
    print(f"model_count={len(suite.MODEL_SPECS)}")
    for kind, spec in suite.MODEL_SPECS.items():
        model = YOLO(str(spec["yaml"]))
        params = sum(p.numel() for p in model.model.parameters())
        print(f"{kind}\t{params}\t{spec['yaml']}")
    print("OK")


if __name__ == "__main__":
    main()
