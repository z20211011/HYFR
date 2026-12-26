"""Conditional flow matching (CFM) prior used by HyFR as the denoising module.

The prior is the OT-CFM U-Net of Tong et al. (conditional-flow-matching).  Only
the frozen velocity network is needed at reconstruction time, so this module
wraps weight loading and the forward call.
"""
import torch
from torchcfm.models.unet.unet import UNetModelWrapper


def build_prior(image_size=200, num_channels=128, num_res_blocks=2,
                channel_mult=(1, 2, 2, 2), attention_resolutions="16",
                dropout=0.1, device="cpu"):
    net = UNetModelWrapper(
        dim=(1, image_size, image_size),
        num_res_blocks=num_res_blocks,
        num_channels=num_channels,
        channel_mult=list(channel_mult),
        num_heads=4,
        num_head_channels=64,
        attention_resolutions=attention_resolutions,
        dropout=dropout,
    ).to(device)
    net.eval()
    return net


def load_prior(weights_path, device="cpu", **kwargs):
    """Load the pretrained CFM velocity network (EMA weights)."""
    net = build_prior(device=device, **kwargs)
    ckpt = torch.load(weights_path, map_location=device)
    state = ckpt["net_model"] if isinstance(ckpt, dict) and "net_model" in ckpt else ckpt
    net.load_state_dict(state)
    net.eval()
    return net


def sample_initial_noise(num_steps, image_size=200, device="cpu"):
    """Standard-normal draws for the probability-flow ODE.

    One sequence is drawn per reconstruction run and reused for every slice of
    the same subject, so that HyFR and PnPFlow see exactly the same trajectory
    (paired comparison) and the reported numbers are reproducible.  The draws
    are made on the CPU and then moved to ``device`` so that the seed fully
    determines them, independently of the GPU model.
    """
    return [torch.randn((1, 1, image_size, image_size)).to(device)
            for _ in range(num_steps)]