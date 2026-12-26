# HyFR: hybrid fusion reconstruction with a conditional flow matching prior

Reference implementation of **HyFR** for low-dose PET reconstruction. 

## Repository layout

```
HyFR/
├── hyfr/
│   ├── operators.py   # parallel-beam Radon operator, Poisson low-dose simulation
│   ├── prior.py       # CFM U-Net wrapper, weight loading, initial-noise sampler
│   ├── solver.py      # HyFR solver and the PnPFlow baseline
│   ├── metrics.py     # PSNR / SSIM / NRMSE (per slice, then averaged)
│   └── data.py        # BrainWeb phantom and clinical PET datasets
├── scripts/
│   ├── reconstruct.py # run HyFR and/or PnPFlow on a list of subjects
│   └── evaluate.py    # subject-level paired statistics
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone <this-repository> HyFR && cd HyFR
conda create -n hyfr python=3.10 -y && conda activate hyfr
pip install -r requirements.txt
```

## Pretrained CFM prior

The velocity network used in the paper is an OT-CFM U-Net trained on
normal-dose PET/CT slices.

**Download:** <https://pan.baidu.com/s/1wiDYUVnq2ZmMgfF7qg6FPg?pwd=fknt 提取码: fknt>

Save the checkpoint as `weights/otcfm_pet_ct_weights.pt`; it is
loaded with `hyfr.load_prior(...)`, which reads the `net_model` entry of the
checkpoint.


## Quick start

BrainWeb, five phantoms, 1 % dose (`1e4` simulated events):

```bash
python scripts/reconstruct.py --data brainweb --dose 1e4 --gpu 0 \
    --data-root /path/to/BrainWeb/ALL_IN_ONE \
    --subjects subject_04 subject_06 subject_20 subject_05 subject_18 \
    --weights weights/otcfm_pet_ct_weights.pt \
    --out-root out/brainweb_1e4
```


## Using the components

```python
import torch
from hyfr import (build_radon, load_prior, poisson_sinogram, MomentumState,
                  sample_initial_noise, HyFRConfig, hyfr_reconstruct)

radon = build_radon(image_size=200, n_angles=180)
prior = load_prior("weights/otcfm_pet_ct_weights.pt", device="cuda:0")

image = torch.rand((1, 1, 200, 200), device="cuda:0")      # [0, 1]
sinogram = poisson_sinogram(image, radon, total_count=1e4)  # low-dose measurement
noise = sample_initial_noise(100, 200, "cuda:0")
reconstruction = hyfr_reconstruct(prior, radon, sinogram, noise, HyFRConfig())

# volume: keep one MomentumState for all slices of a subject (reference setting)
momentum = MomentumState()
for sinogram in sinograms_of_one_subject:
    reconstruction = hyfr_reconstruct(prior, radon, sinogram, noise, HyFRConfig(),
                                      momentum=momentum)
```

## Citation

```bibtex
@article{hyfr2026,
  title   = {PET Reconstruction via Physics-Informed Hybrid Flow Refinement},
  author  = {Qiyang Zhang, Yingying Hu, Hongmei Tang, Lin Yang, Heng Jiang, Wei Fan, Hairong Zheng, Dong Liang, Zhanli Hu},
  journal = {IEEE Transactions on Image Processing},
  year    = {2026}
}
```

## Acknowledgements

The flow prior builds on
[conditional-flow-matching](https://github.com/atong01/conditional-flow-matching)
and the projectors come from [torch-radon](https://github.com/matteo-ronchetti/torch-radon).

## License

Released under the MIT License; see [LICENSE](LICENSE).