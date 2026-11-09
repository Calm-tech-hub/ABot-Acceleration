"""Plot native camera centres, without GT alignment or scale fitting."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot_top_view(poses, output, title="ABot-Recon"):
    poses = np.asarray(poses)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not len(poses):
        raise ValueError('Expected nonempty [frames, 4, 4] C2W poses')
    xyz = poses[:, :3, 3].astype(np.float64)
    if not np.isfinite(xyz).all():
        raise ValueError('Non-finite camera centres')
    xyz -= xyz[0]  # Translate the starting point to the origin; no rescaling.
    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
    ax.plot(xyz[:, 0], xyz[:, 2], color='#2764C5', linewidth=1.5)
    ax.scatter(*xyz[0, [0, 2]], color='#269D56', s=65, label='Start', zorder=3)
    ax.scatter(*xyz[-1, [0, 2]], color='#D54040', marker='X', s=75, label='End', zorder=3)
    ax.set(title=f'{title}\n{len(poses):,} frames',
           xlabel='X (model units)', ylabel='Z (model units)')
    ax.set_aspect('equal', adjustable='datalim')
    ax.margins(0.08)
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(output, dpi=200)
    plt.close(fig)
    print(f'Top view saved: {output}', flush=True)

