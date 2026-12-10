import nibabel as nib
import numpy as np
import torch
from PIL import Image


def load_image_file(file: str) -> torch.Tensor:
    if file.endswith(".pt"):
        tensor = torch.load(file)
        if isinstance(tensor, torch.Tensor) and tensor.is_floating_point():
            torch.nan_to_num_(tensor, nan=0.0, posinf=0.0, neginf=0.0)
        return tensor
    elif file.endswith(".nii.gz") or file.endswith(".nii"):
        nii = nib.load(file)
        data = nii.get_fdata(dtype=np.float32)
        tensor = torch.from_numpy(data)
        # Raw BIDS NIfTI volumes (e.g. quantitative T1map/DWI scans in FOMO300K) may contain
        # NaN/Inf background voxels; sanitize on CPU in DataLoader workers to avoid GPU syncs.
        torch.nan_to_num_(tensor, nan=0.0, posinf=0.0, neginf=0.0)
        return tensor.unsqueeze(0)  # (H,W,D) -> (1,H,W,D) to match .pt channel convention
    elif file.endswith(".png"):
        image = Image.open(file)
        if image.mode == "RGB":
            image = image.convert("L")
        image = np.array(image)
        image = torch.tensor(image)
        return image.unsqueeze(0)
    else:
        raise ValueError(f"Unsupported file format: {file}. Expected .pt, .png, .nii, or .nii.gz and found {file}")
