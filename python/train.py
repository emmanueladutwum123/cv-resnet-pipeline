"""
Train ResNet-18 on CIFAR-10.
Target: 92%+ test accuracy with standard augmentations.

Usage:
    python python/train.py --epochs 100 --out checkpoints/resnet18_cifar10.pt
"""
import argparse
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as T
from pathlib import Path
from model import resnet18


def get_loaders(batch_size: int, num_workers: int = 4):
    train_tfm = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.2, 0.2, 0.2),
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    val_tfm = T.Compose([
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    train_ds = torchvision.datasets.CIFAR10("data", train=True,  download=True, transform=train_tfm)
    val_ds   = torchvision.datasets.CIFAR10("data", train=False, download=True, transform=val_tfm)
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size, shuffle=True,  num_workers=num_workers, pin_memory=True)
    val_dl   = torch.utils.data.DataLoader(val_ds,   batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_dl, val_dl


def train_epoch(model, loader, criterion, optimizer, device, scaler):
    model.train()
    total_loss = correct = n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.amp.autocast(device_type=device.type if hasattr(device, "type") else "cpu", enabled=scaler is not None):
            out  = model(x)
            loss = criterion(out, y)
        optimizer.zero_grad()
        if scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        total_loss += loss.item() * y.size(0)
        correct    += (out.argmax(1) == y).sum().item()
        n          += y.size(0)
    return total_loss / n, 100 * correct / n


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = correct = n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out   = model(x)
        loss  = criterion(out, y)
        total_loss += loss.item() * y.size(0)
        correct    += (out.argmax(1) == y).sum().item()
        n          += y.size(0)
    return total_loss / n, 100 * correct / n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",     type=int,   default=100)
    parser.add_argument("--batch_size", type=int,   default=128)
    parser.add_argument("--lr",         type=float, default=0.1)
    parser.add_argument("--out",        default="checkpoints/resnet18_cifar10.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    train_dl, val_dl = get_loaders(args.batch_size)
    model     = resnet18(num_classes=10).to(device)
    print(f"ResNet-18 params: {model.num_params() / 1e6:.2f}M")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler    = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    best_acc = 0.0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_dl, criterion, optimizer, device, scaler)
        val_loss,   val_acc   = evaluate(model, val_dl, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.2f}% | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.2f}% | "
              f"lr={scheduler.get_last_lr()[0]:.5f} | {elapsed:.0f}s")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"epoch": epoch, "model": model.state_dict(), "acc": best_acc}, args.out)

    print(f"\nBest test accuracy: {best_acc:.2f}%")
    print(f"Checkpoint: {args.out}")


if __name__ == "__main__":
    main()
