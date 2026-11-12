"""Publish identical summaries from immutable per-sequence results without file locks."""
import csv
from io import StringIO
import json
from pathlib import Path
import tempfile
import time


def publish_summary(output, rows, summary):
    # metrics.json files are atomically published once, so complete snapshots are
    # identical across workers. Unique temporary files avoid writer collisions.
    output = Path(output)
    csv_buffer = StringIO(newline='')
    writer = csv.DictWriter(csv_buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    for name, content in [('per_scene.csv', csv_buffer.getvalue()),
                          ('summary.json', json.dumps(summary, indent=2, allow_nan=False) + '\n')]:
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='',
                                             dir=output, prefix=f'.{name}.', suffix='.tmp',
                                             delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(content)
            for attempt in range(5):
                try:
                    temporary.replace(output / name)
                    break
                except PermissionError as error:
                    # Windows can briefly deny two concurrent replacements.
                    if getattr(error, 'winerror', None) not in (5, 32) or attempt == 4:
                        raise
                    time.sleep(.02 * (attempt + 1))
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
