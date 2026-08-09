"""
Parity tests between the PyTorch model and its exported ONNX graph.

These are the tests that matter for a serving pipeline. Everything in
test_model.py checks that the architecture is built correctly; nothing there
would notice if `torch.onnx.export` silently produced a graph that computes
something else. Export is a translation step, and translation steps are where
serving stacks quietly diverge from training.

Three properties are checked:

  1. Numerical agreement between PyTorch and ONNX Runtime on identical inputs.
  2. That the declared dynamic batch axis actually works — the export names
     one, but nothing else in the repo ever runs the graph at a batch size
     other than the one it was traced with.
  3. That exporting from training mode is a real hazard. A model left in
     train() bakes batch statistics into the graph instead of the running
     estimates, and the resulting server disagrees with the model that was
     evaluated. It fails silently and only under some batch sizes, which is
     what makes it worth pinning.
"""
import io
import os
import sys

import numpy as np
import onnxruntime as ort
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from export import INPUT_NAME, export_onnx
from model import resnet18

# ONNX Runtime's graph optimizations reassociate floating-point arithmetic, so
# bit-identical output is not the bar. Measured agreement on this model is
# ~8e-7, so this leaves roughly an order of magnitude of headroom for platform
# and BLAS differences without being loose enough to hide a real divergence.
ABS_TOLERANCE = 1e-5


def export_to_bytes(model: torch.nn.Module, batch: int = 1) -> bytes:
    """Exports through the same function the CLI uses, so these tests cannot
    drift away from the path that actually produces served models."""
    buffer = io.BytesIO()
    export_onnx(model, buffer, batch=batch)
    return buffer.getvalue()


def make_session(model_bytes: bytes) -> ort.InferenceSession:
    options = ort.SessionOptions()
    # Matches the C++ inference binary, so the tests exercise the same graph
    # transformations that production would.
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = 4
    return ort.InferenceSession(model_bytes, options, providers=["CPUExecutionProvider"])


@pytest.fixture(scope="module")
def exported():
    torch.manual_seed(0)
    model = resnet18(num_classes=10).eval()
    return model, make_session(export_to_bytes(model))


def torch_logits(model: torch.nn.Module, x: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        return model(x).numpy()


def test_onnx_matches_pytorch_at_export_batch_size(exported):
    model, session = exported
    torch.manual_seed(1)
    x = torch.randn(1, 3, 32, 32)

    expected = torch_logits(model, x)
    actual = session.run(None, {INPUT_NAME: x.numpy()})[0]

    assert actual.shape == expected.shape
    assert np.abs(actual - expected).max() < ABS_TOLERANCE


@pytest.mark.parametrize("batch", [1, 2, 5, 16, 64])
def test_dynamic_batch_axis_is_real(exported, batch):
    """The export declares a dynamic batch axis; this is what proves it."""
    model, session = exported
    torch.manual_seed(batch)
    x = torch.randn(batch, 3, 32, 32)

    expected = torch_logits(model, x)
    actual = session.run(None, {INPUT_NAME: x.numpy()})[0]

    assert actual.shape == (batch, 10)
    assert np.abs(actual - expected).max() < ABS_TOLERANCE


def test_predicted_classes_agree(exported):
    """
    The property a classifier server actually has to preserve. Logit drift
    within tolerance is acceptable; a different argmax is a different product.
    """
    model, session = exported
    torch.manual_seed(2)
    x = torch.randn(32, 3, 32, 32)

    expected = torch_logits(model, x).argmax(axis=1)
    actual = session.run(None, {INPUT_NAME: x.numpy()})[0].argmax(axis=1)

    assert np.array_equal(actual, expected)


def test_batching_does_not_change_per_sample_output(exported):
    """
    A sample must score the same whether served alone or inside a batch.
    Dynamic batching in a serving layer depends on this, and a BatchNorm left
    in training mode breaks exactly this property.
    """
    _, session = exported
    torch.manual_seed(3)
    x = torch.randn(8, 3, 32, 32).numpy()

    batched = session.run(None, {INPUT_NAME: x})[0]
    individually = np.concatenate(
        [session.run(None, {INPUT_NAME: x[i : i + 1]})[0] for i in range(x.shape[0])]
    )

    assert np.abs(batched - individually).max() < ABS_TOLERANCE


def test_inference_is_deterministic(exported):
    _, session = exported
    torch.manual_seed(4)
    x = torch.randn(4, 3, 32, 32).numpy()

    first = session.run(None, {INPUT_NAME: x})[0]
    second = session.run(None, {INPUT_NAME: x})[0]

    assert np.array_equal(first, second)


def _train_mode_export(model: torch.nn.Module, batch: int) -> bytes:
    """Exports with training-mode semantics explicitly requested."""
    buffer = io.BytesIO()
    torch.onnx.export(
        model,
        torch.randn(batch, 3, 32, 32),
        buffer,
        opset_version=17,
        input_names=[INPUT_NAME],
        output_names=["logits"],
        dynamic_axes={INPUT_NAME: {0: "batch"}, "logits": {0: "batch"}},
        do_constant_folding=True,
        dynamo=False,
        training=torch.onnx.TrainingMode.TRAINING,
    )
    return buffer.getvalue()


def test_training_mode_semantics_change_the_graph_substantially():
    """
    Quantifies the hazard that BatchNorm mode represents for a serving stack.

    With training semantics the graph normalizes by the statistics of whatever
    batch it is handed rather than the running estimates. It still loads, still
    returns ten logits, and is wrong by an enormous margin -- measured here at
    order 1 against logits of the same magnitude, versus the ~1e-6 that
    correctly-exported graphs disagree by.

    Worth knowing precisely because the failure is silent. Nothing raises and
    every shape is right.
    """
    torch.manual_seed(5)
    model = resnet18(num_classes=10)

    # Move the running statistics away from their initial values so the two
    # normalizations genuinely differ.
    model.train()
    for _ in range(3):
        model(torch.randn(16, 3, 32, 32))

    model.eval()
    correct = make_session(export_to_bytes(model, batch=16))
    diverged = make_session(_train_mode_export(model, batch=16))

    torch.manual_seed(6)
    x = torch.randn(16, 3, 32, 32).numpy()
    good = correct.run(None, {INPUT_NAME: x})[0]
    bad = diverged.run(None, {INPUT_NAME: x})[0]

    assert np.abs(good - bad).max() > 0.1, (
        "training-mode export made no difference -- BatchNorm running "
        "statistics may not have diverged, which would make this vacuous"
    )


def test_export_is_eval_safe_even_from_a_model_left_in_train_mode():
    """
    A caller who hands over a model still in train() must still get the
    evaluated model's graph.

    Two things protect that, and it is worth being precise about which does the
    work. `torch.onnx.export` already defaults to `training=TrainingMode.EVAL`,
    so the exporter forces eval semantics on its own -- measured divergence
    from a train()-mode model is ~3.6e-06, i.e. none. The explicit `model.eval()`
    in export_onnx is therefore belt-and-braces rather than the sole guard, but
    it is worth keeping: that default has changed before (the exporter backend
    itself flipped to dynamo in PyTorch 2.9), and the cost of stating the
    intent is one line.
    """
    torch.manual_seed(7)
    model = resnet18(num_classes=10)

    model.train()
    for _ in range(3):
        model(torch.randn(16, 3, 32, 32))

    # Deliberately left in training mode.
    assert model.training
    session = make_session(export_to_bytes(model, batch=16))

    model.eval()
    torch.manual_seed(8)
    x = torch.randn(16, 3, 32, 32)
    expected = torch_logits(model, x)
    actual = session.run(None, {INPUT_NAME: x.numpy()})[0]

    assert np.abs(actual - expected).max() < ABS_TOLERANCE
