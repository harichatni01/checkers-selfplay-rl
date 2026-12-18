import torch
from torch import nn

from game import encode


class ValueNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1), nn.Tanh())

    def forward(self, positions):
        return self.layers(positions).squeeze(-1)

    @torch.inference_mode()
    def evaluate(self, board):
        return self(torch.tensor(encode(board), dtype=torch.float32)).item()


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = ValueNetwork()
    model.load_state_dict(checkpoint["model_state"])
    return model.eval()
