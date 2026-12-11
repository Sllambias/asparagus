from asparagus.functional.loading import load_image_file
from asparagus.modules.datasets.TrainDataset import FileDataset
from typing import Any, Dict


class PretrainDataset(FileDataset):
    def load_sample(self, index: int) -> Dict[str, Any]:
        file = self.files[index]
        return {"file_path": file, "image": load_image_file(file), "transforms_applied": {}}
