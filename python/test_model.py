import pytest
import torch
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from model import resnet18, ResNet, BasicBlock


def test_resnet_output_shape():
    model = resnet18(num_classes=10)
    model.eval()
    x = torch.randn(4, 3, 32, 32)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (4, 10)


def test_resnet_param_count():
    model = resnet18()
    params = model.num_params()
    # ResNet-18 on CIFAR-10 should be ~11M
    assert 10_000_000 < params < 12_000_000, f"Unexpected param count: {params}"


def test_basic_block_identity():
    block = BasicBlock(64, 64, stride=1)
    x = torch.randn(2, 64, 16, 16)
    out = block(x)
    assert out.shape == x.shape


def test_basic_block_downsample():
    block = BasicBlock(64, 128, stride=2)
    x = torch.randn(2, 64, 16, 16)
    out = block(x)
    assert out.shape == (2, 128, 8, 8)


def test_resnet_gradient_flow():
    model = resnet18()
    x = torch.randn(2, 3, 32, 32, requires_grad=True)
    y = torch.randint(0, 10, (2,))
    out = model(x)
    loss = torch.nn.CrossEntropyLoss()(out, y)
    loss.backward()
    assert x.grad is not None
    assert not torch.isnan(x.grad).any()


def test_batch_independence():
    model = resnet18()
    model.eval()
    x = torch.randn(4, 3, 32, 32)
    with torch.no_grad():
        out_batch = model(x)
        out_single = model(x[:1])
    assert torch.allclose(out_batch[:1], out_single, atol=1e-5)
