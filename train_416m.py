#!/usr/bin/env python3
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import abot_accel  # Select only this repository's vendored ABot.
from abot_accel.training.cli_416m import main

if __name__ == "__main__":
    main()
