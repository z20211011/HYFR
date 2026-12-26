"""Forward/backward projection operators and classical baselines.

All images are float tensors of shape (1, 1, H, W) scaled to [0, 1]; sinograms
are the Radon transform of those images, shape (1, 1, n_detectors, n_angles).
"""
import numpy as np
import torch
from torch_radon import Radon


def build_radon(image_size=200, n_angles=180):
    """Parallel-beam Radon operator with the settings used in the paper."""
    det_count = int(np.floor(image_size * np.sqrt(2) + 0.5))
    angles = np.linspace(0, np.pi, n_angles, endpoint=False)
    return Radon(image_size, angles, det_count=det_count, clip_to_circle=True)


@torch.no_grad()
def poisson_sinogram(image, radon, total_count):
    """Simulate a low-dose acquisition.

    Args:
        image: (1, 1, H, W) tensor in [0, 1].
        radon: operator returned by build_radon().
        total_count: expected total number of detected events. Lower values
            mean lower dose; the paper uses 1e4 / 3e4 / 5e4, i.e. 1 %, 2.5 %
            and 5 % of the full-count projections.
    """
    projected = radon.forward(image)
    scale = total_count / projected.sum()      # 0-dim tensor, as in the paper code
    noisy = torch.poisson(projected * scale) / scale
    noisy[noisy < 0] = 0
    return noisy.to(image.device)