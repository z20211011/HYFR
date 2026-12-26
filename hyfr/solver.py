"""HyFR and the PnP-Flow baseline.

HyFR (hybrid fusion reconstruction) alternates three operations per iteration:

1. one EM-preconditioned data-consistency step

       z_n = clip( x_n - diag(x_n / A^T 1) A^T (1 - y / (A x_n)), 0, 1 )

2. one step of the CFM probability-flow ODE, driven by the frozen velocity
   network v_theta, evaluated at t_n = n / N

       v_n  = v_theta(t_n, t_n z_n + (1 - t_n) eps_n)
       d_n  = clip( t_n z_n + (1 - t_n) eps_n + v_n (1 - t_n), -1, 1 )

3. hybrid fusion of the prior estimate d_n and the data-consistent iterate z_n
   with weight beta

       x_{n+1} = clip( beta d_n + (1 - beta) z_n )   (mapped back to [0, 1])
       x_{n+1} = clip( x_{n+1} + alpha (theta_n - 1) / theta_{n+1} (x_{n+1} - x_n) )

The last line is the FISTA momentum term; alpha = 1e-4 keeps it a small
extrapolation.  The fusion weight is either a constant beta or, in the paper's
configuration, a per-slice constant chosen from the sinogram's 99.9th
percentile (sparse high-activity slices keep a weaker prior).

PnPFlow (pnpflow_reconstruct) is the same scheme without the EM preconditioner
gradient damping term mu, without momentum and with a fixed beta = 0.85.
"""
from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class MomentumState:
    """FISTA momentum factor, kept mutable so it can be carried over slices.

    The reference implementation used for the paper creates this state once per
    subject and reuses it for every slice, i.e. the momentum factor of slice k+1
    starts from the value reached at the end of slice k.  Passing a fresh state
    per slice restarts the schedule at ``theta = 1.1`` and changes the image by
    ~1e-2 in intensity units (the fixed point is unaffected).
    """
    theta: float = 1.1


@dataclass
class AdaptiveWeight:
    """Per-slice fusion weight from the sinogram 99.9th percentile."""
    t_hot: float = 28.0
    t_cold: float = 28.0
    b_hot: float = 0.70
    b_mid: float = 0.90
    b_cold: float = 0.90


@dataclass
class HyFRConfig:
    image_size: int = 200
    num_steps: int = 100
    mu: float = 1e-6            # gradient damping on the EM-preconditioned step
    step_scale: float = 1.0     # data-consistency step size
    theta: float = 1.1          # FISTA momentum factor
    alpha: float = 1e-4         # momentum multiplier
    beta: float = 0.90          # constant fusion weight (when adapt is None)
    adapt: AdaptiveWeight = field(default_factory=AdaptiveWeight)


@dataclass
class PnPFlowConfig:
    image_size: int = 200
    num_steps: int = 100
    beta: float = 0.85


def slice_weight(sinogram, config):
    """Fusion weight of one slice (adaptive rule of the paper)."""
    if config.adapt is None:
        return config.beta
    q = float(torch.quantile(sinogram.reshape(-1).float(), 0.999))
    if q < config.adapt.t_hot:
        return config.adapt.b_hot
    if q < config.adapt.t_cold:
        return config.adapt.b_mid
    return config.adapt.b_cold


@torch.no_grad()
def hyfr_reconstruct(prior, radon, sinogram, noise, config, momentum=None):
    """HyFR on a single slice.

    Args:
        prior: frozen CFM velocity network v_theta(t, x).
        radon: parallel-beam operator (see hyfr.operators.build_radon).
        sinogram: (1, 1, n_det, n_angles) noisy measurements.
        noise: list of num_steps standard-normal tensors (see hyfr.prior).
        config: HyFRConfig.
        momentum: optional MomentumState shared across the slices of a subject
            (this is what the paper's runs used, see MomentumState).
    Returns:
        (1, 1, H, W) tensor in [0, 1].
    """
    device = sinogram.device
    size = config.image_size
    x = torch.ones((1, 1, size, size), device=device)
    ones = torch.ones_like(sinogram)
    normal = radon.backprojection(ones)
    beta = slice_weight(sinogram, config)
    state = MomentumState(config.theta) if momentum is None else momentum

    for n in range(config.num_steps):
        previous = x

        # 1) EM-preconditioned data-consistency step
        proj = radon.forward(x)
        ratio = proj.clone()
        nonzero = proj != 0
        ratio[nonzero] = sinogram[nonzero] / proj[nonzero]
        grad = radon.backprojection(ones - ratio) - config.mu * x
        precond = torch.ones_like(x)
        precond[normal != 0] = x[normal != 0] / normal[normal != 0]
        z = torch.clamp(x - config.step_scale * grad * precond, 0.0, 1.0)
        z = (z - 0.5) * 2.0

        # 2) one CFM probability-flow step
        t = n / config.num_steps
        field = t * z + (1.0 - t) * noise[n]
        velocity = prior(torch.tensor([t], dtype=torch.float32, device=device), field)
        denoised = torch.clamp(field + velocity * (1.0 - t), -1.0, 1.0)

        # 3) hybrid fusion + FISTA momentum
        x = torch.clamp((beta * denoised + (1.0 - beta) * z) / 2.0 + 0.5, 0.0, 1.0)
        theta_next = (1.0 + np.sqrt(1.0 + 4.0 * state.theta ** 2)) / 2.0
        x = x + config.alpha * (state.theta - 1.0) / theta_next * (x - previous)
        x = torch.clamp(x, 0.0, 1.0)
        state.theta = theta_next

    return x


@torch.no_grad()
def pnpflow_reconstruct(prior, radon, sinogram, noise, config):
    """PnPFlow baseline: forward-backward splitting with the same flow prior."""
    device = sinogram.device
    size = config.image_size
    x = torch.ones((1, 1, size, size), device=device)
    ones = torch.ones_like(sinogram)
    normal = radon.backprojection(ones)

    for n in range(config.num_steps):
        proj = radon.forward(x)
        ratio = proj.clone()
        nonzero = proj != 0
        ratio[nonzero] = sinogram[nonzero] / proj[nonzero]
        grad = radon.backprojection(ones - ratio)
        precond = torch.ones_like(x)
        precond[normal != 0] = x[normal != 0] / normal[normal != 0]
        z = torch.clamp(x - grad * precond, 0.0, 1.0)
        z = (z - 0.5) * 2.0

        t = n / config.num_steps
        field = t * z + (1.0 - t) * noise[n]
        velocity = prior(torch.tensor([t], dtype=torch.float32, device=device), field)
        denoised = torch.clamp(field + velocity * (1.0 - t), -1.0, 1.0)

        x = torch.clamp((config.beta * denoised + (1.0 - config.beta) * z) / 2.0 + 0.5,
                        0.0, 1.0)
    return x