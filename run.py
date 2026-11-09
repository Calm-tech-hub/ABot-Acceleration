#!/usr/bin/env python3
"""Run a release from any working directory without installing experiment code."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
from abot_accel.cli import main
if __name__ == '__main__':
    main()
