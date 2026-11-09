"""ABot compression with an optional, separate optimized execution backend."""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VENDOR_ROOT = PROJECT_ROOT / 'third_party' / 'abot'
existing = sys.modules.get('abot_recon')
if existing is not None and VENDOR_ROOT not in Path(existing.__file__).resolve().parents:
    raise ImportError('Load abot_accel before another abot_recon installation in this process')
sys.path.insert(0, str(VENDOR_ROOT))
__version__ = '0.1.0'
