import torch
from torch.utils.data import Dataset

class TextDataset(Dataset):

    def __init__(self, tokens, sequence_length):
        self.tokens = torch.as_tensor(
            tokens, dtype=torch.long
        )

        self.sequence_length = sequence_length

    def __len__(self):
        return max(0, len(self.tokens) - self.sequence_length)

    def __getitem__(self, index):
        x = self.tokens[index:index + self.sequence_length]
        y = self.tokens[index + 1:index + self.sequence_length + 1]

        return x, y