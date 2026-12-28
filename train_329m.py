#!/usr/bin/env python3
"""Fine-tune Sframe_rot80 with the same staged training loop as the 278M student."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from abot_accel.training.cli_278m import main

if __name__ == "__main__":
    main(variant="329m")
