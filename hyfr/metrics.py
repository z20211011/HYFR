"""Image-quality metrics used in the paper (per 2-D slice)."""
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as _psnr
from skimage.metrics import structural_similarity as _ssim


def psnr(reference, reconstruction, data_range=None):
    if data_range is None:
        data_range = float(reference.max() - reference.min())
    return float(_psnr(reference, reconstruction, data_range=data_range))


def ssim(reference, reconstruction, data_range=None):
    if data_range is None:
        data_range = float(reference.max() - reference.min())
    return float(_ssim(reference, reconstruction, data_range=data_range))


def nrmse(reference, reconstruction):
    """L2 error normalised by the dynamic range of the reference slice."""
    scale = float(reference.max() - reference.min())
    return float(np.sqrt(np.mean((reconstruction - reference) ** 2)) / scale)


def slice_metrics(reference, reconstruction):
    data_range = float(reference.max() - reference.min())
    return {
        "psnr": psnr(reference, reconstruction, data_range),
        "ssim": ssim(reference, reconstruction, data_range),
        "nrmse": nrmse(reference, reconstruction),
    }


def volume_metrics(reference, reconstruction):
    """Average of the per-slice metrics over a (D, H, W) volume."""
    keys = ("psnr", "ssim", "nrmse")
    values = [slice_metrics(reference[i], reconstruction[i])
              for i in range(reference.shape[0])]
    return {k: float(np.mean([v[k] for v in values])) for k in keys}