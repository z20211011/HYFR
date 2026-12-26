"""Datasets used in the paper.

Both datasets expose 2-D axial slices rescaled to [-1, 1] (the CFM prior's
input convention) together with a scale factor that maps reconstructions back
to the physical activity values before metrics are computed.
"""
import json
import os

import numpy as np
import pydicom as dcm
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class BrainWebDataset(Dataset):
    """2-D slices of the BrainWeb PET phantom (one subject = one .tiff list)."""

    def __init__(self, file_paths, image_size=200):
        self.file_paths = list(file_paths)
        self.image_size = image_size

    @staticmethod
    def resolve_subject(root, subject):
        """Return (split, sorted slice paths) for e.g. subject_04 under root."""
        for split in ("Test", "Train"):
            files = sorted(
                [os.path.join(root, split, f) for f in os.listdir(os.path.join(root, split))
                 if f.startswith(subject + "_")],
                key=lambda p: int(os.path.basename(p).split("_")[2].split(".")[0]))
            if files:
                return split, files
        raise FileNotFoundError(f"{subject} not found under {root}")

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, index):
        image = Image.open(self.file_paths[index]).resize((self.image_size, self.image_size))
        array = np.asarray(image, dtype=np.float32)
        array = (array - array.min()) / (array.max() - array.min())
        tensor = torch.from_numpy(array * 2.0 - 1.0)[None]
        return tensor, 1.0


class LDPETDataset(Dataset):
    """Low-dose / normal-dose PET pairs listed in a JSON file.

    The JSON is a flat list of normal-dose DICOM paths, grouped per patient.
    ``index_range`` selects a slice range in that flat list; use
    ``clinical_patient_ranges`` to obtain the range of one patient.
    """

    def __init__(self, json_path, index_range=None, dose_level="D4", image_size=200):
        with open(json_path) as f:
            paths = json.load(f)
        lo, hi = (0, len(paths)) if index_range is None else index_range
        self.paths = paths[lo:hi]
        self.dose_level = dose_level
        self.image_size = image_size
        self.resize = transforms.Resize((image_size, image_size))

    def __len__(self):
        return len(self.paths)

    def _load(self, path):
        ds = dcm.dcmread(path)
        slope = ds.get((0x0028, 0x1053)).value
        series_max = ds.get((0x0028, 0x0109)).value
        slice_max = ds.get((0x0028, 0x0107)).value
        image = torch.FloatTensor(ds.pixel_array) / slice_max
        image = self.resize(image[None])
        factor = slice_max * slope / series_max
        return image, factor

    def __getitem__(self, index):
        normal, factor = self._load(self.paths[index])
        return normal * 2.0 - 1.0, factor


def clinical_patient_ranges(json_path):
    """[(patient_id, first_index, last_index)] in the order of the JSON list."""
    with open(json_path) as f:
        paths = json.load(f)
    ranges, current, start = [], None, 0
    for i, path in enumerate(paths):
        patient = path.split("/")[-3]
        if patient != current:
            if current is not None:
                ranges.append((current, start, i - 1))
            current, start = patient, i
    ranges.append((current, start, len(paths) - 1))
    return ranges