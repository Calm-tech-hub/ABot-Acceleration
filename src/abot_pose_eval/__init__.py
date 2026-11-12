"""Official ABot-Recon pose evaluation with the shared quality protocol."""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VENDOR_ROOT = PROJECT_ROOT / "third_party" / "abot"
existing = sys.modules.get("abot_recon")
if existing is not None and VENDOR_ROOT not in Path(existing.__file__).resolve().parents:
    raise ImportError("Load abot_pose_eval before another abot_recon installation")
sys.path.insert(0, str(VENDOR_ROOT))
