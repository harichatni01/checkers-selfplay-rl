import torch

from game import encode, new_board
from model import ValueNetwork


def test_opening_encoding_has_24_occupied_squares():
    encoded = encode(new_board())
    assert len(encoded) == 128
    assert encoded[:32] == (1.0,) * 12 + (0.0,) * 20
    assert encoded[64:96] == (0.0,) * 20 + (1.0,) * 12
    assert sum(encoded) == 24


def test_rotation_color_swap_and_side_swap_preserve_encoding():
    original = encode(new_board("B:WK14,23:B9"))
    rotated = encode(new_board("W:W24:BK19,10"))
    assert original == rotated
    assert [i for i, value in enumerate(original) if value] == [8, 86, 109]


def test_batch_produces_eight_signed_values():
    predictions = ValueNetwork()(torch.tensor([encode(new_board())] * 8))
    assert predictions.shape == (8,)
    assert (predictions.abs() <= 1).all()
