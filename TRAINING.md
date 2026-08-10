# Training

## Verified run

A short run, recorded here because it is the accuracy evidence this repository
can actually stand behind. Three epochs, default hyperparameters, on an Apple
M2 via the MPS backend:

```
Device: mps
ResNet-18 params: 11.17M
Epoch   1/3 | train_loss=1.7049 train_acc=44.48% | val_loss=1.6904 val_acc=47.48% | lr=0.07500 | 228s
Epoch   2/3 | train_loss=1.2346 train_acc=67.53% | val_loss=1.1542 val_acc=71.63% | lr=0.02500 | 450s
Epoch   3/3 | train_loss=1.0079 train_acc=78.23% | val_loss=1.0198 val_acc=78.26% | lr=0.00000 | 684s

Best test accuracy: 78.26%
```

Reproduce with `python python/train.py --epochs 3`.

What this establishes is narrow and worth stating precisely: the pipeline
learns, the loss falls, validation tracks training rather than diverging, and
the run produces a checkpoint the export path can consume. **It does not
establish the ~92% figure.**

Note the learning rate: the cosine schedule anneals over `--epochs`, so a
3-epoch run completes a full cosine cycle in three steps and reaches zero by
the end. That is why 78% arrives so quickly — it is a complete, if very short,
schedule rather than the first three epochs of a longer one. Do not read the
per-epoch numbers here as a preview of what a 100-epoch run looks like at
epochs 1 through 3.

At roughly 228 seconds per epoch on this hardware, the full 100-epoch recipe is
about six hours.

## The full recipe

```bash
python python/train.py --epochs 100
```

- ResNet-18 with the CIFAR stem (3x3 conv, stride 1, no max-pool) rather than
  the ImageNet stem, which would discard most of a 32x32 input immediately
- Nesterov SGD, lr 0.1, momentum 0.9, weight decay 5e-4
- Cosine annealing over the full epoch count
- Label smoothing 0.1
- RandomCrop(32, padding=4), RandomHorizontalFlip, ColorJitter(0.2, 0.2, 0.2)
- Gradient clipping at norm 1.0
- Mixed precision via `GradScaler` on CUDA; full precision on MPS and CPU

The recipe targets ~92% test accuracy. That number is not verified here — no
checkpoint is shipped and CI does not train, because a six-hour run is not
something a pull request should wait on. Re-derive it before quoting it.

## Export, verified against the trained checkpoint

```
$ python python/export.py --checkpoint checkpoints/resnet18_cifar10.pt --out model.onnx
ONNX model exported to model.onnx
Model accuracy at export: 78.26%
ONNX Runtime verification passed — output shape: (4, 10)
Max |PyTorch - ONNX| over a batch of 4: 1.669e-06

$ ./cpp/build/inference model.onnx
Model loaded: model.onnx
Predicted class: 0 (airplane)
```

The parity figure is measured on the trained weights, not on a randomly
initialized model, and agrees with the ~8e-7 the test suite sees on random
initialization. Export accuracy is read from the checkpoint rather than
recomputed.
