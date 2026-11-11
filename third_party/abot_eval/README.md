# Native ABot evaluation subset

These files are copied **without modification** from the local ABot-Recon source tree at the revision recorded in `source_manifest.json`. The SHA256 map records the exact copied files (including any local source changes at extraction time).

Only the 7Scenes evaluator and its transitive helper dependencies are included. Empty `__init__.py` files and `.project-root` are packaging markers. ABot's neural network comes from the project's existing `third_party/abot`; no second copy of the network is introduced.

The adapter lives in `src/abot_accel/evaluation/native_model.py`. `evaluate_7scenes.py` invokes native `mv_recon.eval.main.__wrapped__` using the native 7Scenes configuration with explicit model/path/scene overrides. Dataset loading, preprocessing math, alignment, metrics, and output-grid mapping remain in this unmodified source subset.

See LICENSE, MODEL_LICENSE.md, NOTICE and THIRD_PARTY_NOTICES.md for upstream terms and attributions. See `docs/EVALUATION_7SCENES.md` in the project root for use and limitations.
