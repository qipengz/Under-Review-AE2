import torch
from torch.utils.data import Dataset

#Define dataclass for the dataset
class CustomDataset(Dataset):
    def __init__(self, data, color):
        self.data = torch.from_numpy(data).float()
        self.color = color

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.color[idx], idx