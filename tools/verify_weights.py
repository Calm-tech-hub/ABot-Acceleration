"""Verify every recorded weight file; no GPU or model initialization."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights-dir', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'weights')
    args = parser.parse_args()
    manifest = json.loads((args.weights_dir / 'manifest.json').read_text())
    for name, expected in manifest['files'].items():
        digest = hashlib.sha256()
        with (args.weights_dir / name).open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise RuntimeError(f'Checksum mismatch: {name}')
        print('OK', name, flush=True)
    print(f"Verified {len(manifest['files'])} files.")


if __name__ == '__main__':
    main()
