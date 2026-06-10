import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from models import CelbNet


def test_celbnet_forward_pass():
    model = CelbNet(num_classes=10)
    x = torch.randn(2, 3, 128, 128)
    out = model(x)
    assert out.shape == (2, 10)


def test_celbnet_default_num_classes():
    model = CelbNet()
    x = torch.randn(1, 3, 128, 128)
    out = model(x)
    assert out.shape == (1, 105)
