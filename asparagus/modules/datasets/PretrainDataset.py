import logging
import torch
from asparagus.functional.loading import load_image_file
from asparagus.modules.datasets.TrainDataset import FileDataset


class PretrainDataset(FileDataset):
    def __getitem__(self, idx):
        file = self.get_existing_file(idx)
        data = load_image_file(file)
        data_dict = {"file_path": file, "image": data, "transforms_applied": {}}
        data_dict = self._transform(data_dict)  # CPU transforms only here
        img = data_dict["image"]
        if isinstance(img, torch.Tensor) and img.is_floating_point() and not torch.isfinite(img).all():
            logging.warning(f"Non-finite values after transforms in {file}; replacing with 0.0")
            torch.nan_to_num_(img, nan=0.0, posinf=0.0, neginf=0.0)
        return data_dict
