import logging
import nibabel as nib
import numpy as np
import os
import polars
import torch
import torchvision
from asparagus.functional.loading import load_image_file
from asparagus.functional.nonfinite import has_nonfinite
from asparagus.paths import get_data_path, get_source_labels_path
from gardening_tools.functional.nibabel_utils import reorient_nib_image
from gardening_tools.functional.paths.read import load_pickle, read_file_to_nifti_or_np
from gardening_tools.functional.type_conversions import nifti_or_np_to_np
from torch.utils.data import Dataset
from typing import Any, Dict, Optional


class FileDataset(Dataset):
    """Samples loaded from a list of files, each passed through the optional transforms."""

    def __init__(
        self,
        files: list,
        transforms: Optional[torchvision.transforms.Compose] = None,
        nonfinite_action: Optional[str] = None,
    ):
        super().__init__()
        if nonfinite_action not in (None, "raise", "skip", "zero"):
            raise ValueError(f"nonfinite_action must be None, 'raise', 'skip' or 'zero', got {nonfinite_action!r}")

        self.files = files
        self.transforms = transforms
        self.nonfinite_action = nonfinite_action

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        # A missing or skipped file is replaced by the file at the next index, so batches keep their size
        for offset in range(len(self.files)):
            index = (idx + offset) % len(self.files)
            if not os.path.isfile(self.files[index]):
                logging.debug(f"Skipping missing file: {self.files[index]}")
                continue
            data_dict = self.handle_nonfinite(self.load_sample(index))
            if data_dict is None:
                continue
            data_dict = self.handle_nonfinite(self._transform(data_dict))
            if data_dict is not None:
                return data_dict
        raise ValueError("Every file in the dataset is missing or has NaN or Inf in its image")

    def load_sample(self, index: int) -> Dict[str, Any]:
        """The sample dict of the file at index, before the transforms."""
        raise NotImplementedError

    def handle_nonfinite(self, data_dict: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """The sample, with NaN and Inf in its image set to 0 for "zero", or None for "skip" if it has any."""
        if self.nonfinite_action is None or not has_nonfinite(data_dict["image"]):
            return data_dict
        file = data_dict["file_path"]
        if self.nonfinite_action == "raise":
            raise ValueError(f"{file} has NaN or Inf in its image. Set nonfinite_action to 'skip' or 'zero' to train anyway.")
        if self.nonfinite_action == "skip":
            logging.warning(f"Skipping {file}: its image has NaN or Inf")
            return None
        logging.warning(f"Setting NaN and Inf to 0 in {file}")
        torch.nan_to_num_(data_dict["image"], nan=0.0, posinf=0.0, neginf=0.0)
        return data_dict

    def _transform(self, data_dict):
        if self.transforms is not None:
            data_dict = self.transforms(data_dict)
        return data_dict


class SegDataset(FileDataset):
    def load_sample(self, index: int) -> Dict[str, Any]:
        file = self.files[index]
        data = torch.load(file)
        foreground_locations = load_pickle(file.replace(".pt", ".pkl"))["foreground_locations"]
        return {
            "file_path": file,
            "image": data[:-1],
            "label": data[-1:],
            "foreground_locations": foreground_locations,
            "transforms_applied": {},
        }

    def _transform(self, data_dict):
        data_dict = super()._transform(data_dict)
        data_dict.pop("foreground_locations")
        return data_dict


class ClsRegDataset(FileDataset):
    def load_sample(self, index: int) -> Dict[str, Any]:
        file = self.files[index]
        data = torch.load(file)
        return {
            "file_path": file,
            "image": data[0],
            "CLSREG_label": data[1],
            "transforms_applied": {},
        }


class TableClsRegDataset(FileDataset):
    """Image files whose label is in a table, found by file path. Labels below label_cutoff become 1 and the rest 0."""

    def __init__(
        self,
        files: list,
        table: polars.DataFrame,
        label_cutoff: float,
        transforms: Optional[torchvision.transforms.Compose] = None,
        nonfinite_action: Optional[str] = None,
    ):
        """
        Args:
            files: Image files.
            table: The columns file_path and label, with one row per file.
            label_cutoff: Labels below it become 1 and the rest 0.
            transforms: Transforms of the sample dict.
            nonfinite_action: As in FileDataset.
        """
        super().__init__(files, transforms=transforms, nonfinite_action=nonfinite_action)
        # The labels are looked up here, in the main process, because polars hangs when it is called in a forked
        # DataLoader worker. The workers only index the numpy array.
        split = polars.DataFrame({"file_path": files}, schema={"file_path": polars.String}).with_row_index("order")
        split = split.join(table, on="file_path", how="left").sort("order")
        unlabelled = split.filter(polars.col("label").is_null())["file_path"]
        assert len(unlabelled) == 0, f"{len(unlabelled)} files have no label in the table, such as {unlabelled[0]}"
        self.labels = (split["label"] < label_cutoff).cast(polars.Float32).to_numpy()

    def load_sample(self, index: int) -> Dict[str, Any]:
        file = self.files[index]
        return {
            "file_path": file,
            "image": load_image_file(file),
            "CLSREG_label": torch.tensor([self.labels[index]]),
            "transforms_applied": {},
        }


class TableClsRegTestDataset(TableClsRegDataset):
    def __getitem__(self, idx):
        return self._transform(self.load_sample(idx))


class SegTestDataset(FileDataset):
    def __getitem__(self, idx):
        file = self.files[idx]
        data = torch.load(file)
        properties = load_pickle(file.replace(".pt", ".pkl"))
        src_label = self._get_src_label(file, properties)

        id = "_".join(file.split("/")[-3:]).replace(".pt", "")
        data_dict = {
            "file_path": file,
            "image": data[:-1],
            "label": data[-1:],
            "src_label": src_label,
            "properties": properties,
            "id": id,
        }

        return self._transform(data_dict)

    def _get_src_label(self, file, properties):
        # source label is the label from the original dataset without any preprocessing
        src_label_path = file.replace(get_data_path(), get_source_labels_path()).replace(".pt", "_label.nii.gz")
        src_label_nii = read_file_to_nifti_or_np(src_label_path)
        src_label_nii = reorient_nib_image(
            src_label_nii,
            original_orientation=properties["original_orientation"],
            target_orientation=properties["new_direction"],
        )
        src_label_npy = nifti_or_np_to_np(src_label_nii)
        return torch.from_numpy(src_label_npy).float().unsqueeze(0).unsqueeze(0)


class ClsRegTestDataset(FileDataset):
    def __getitem__(self, idx):
        file = self.files[idx]
        data = torch.load(file)
        data_dict = {
            "file_path": file,
            "image": data[0],
            "CLSREG_label": data[1],
        }

        return self._transform(data_dict)


class SingleSubjectPredictDataset(FileDataset):
    def __len__(self):
        return 1

    def __getitem__(self, idx):
        properties = {}
        all_channels = []
        for file in self.files:
            if file.endswith(".pt"):
                data = torch.load(file)
            elif file.endswith(".npy"):
                data = torch.from_numpy(np.load(file))
            elif file.endswith(".nii") or file.endswith(".nii.gz"):
                data = nib.load(file)
                properties["nifti_metadata"] = {
                    "affine": data.affine,
                    "header": data.header,
                    "reoriented": False,
                }
                data = torch.from_numpy(data.get_fdata()[np.newaxis])
            else:
                raise ValueError(f"Unsupported file type: {file}")
            data = data.float()
            all_channels.append(data)

        data = torch.vstack(all_channels)
        properties["original_size"] = data.shape[1:]  # Exclude channel dimension
        data_dict = {
            "file_path": file,
            "image": data,
            "properties": properties,
        }

        return self._transform(data_dict)
