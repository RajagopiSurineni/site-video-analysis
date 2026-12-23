"""Stage 1 of the POC: train a wall-defect classifier on the cleaned BD3 dataset.

What it does
  - Loads the train/val/test folders made by clean_bd3.py --copy
  - Fine-tunes a small ImageNet-pretrained ResNet18 (only the last block + final layer are trained,
    which keeps it fast). Runs on the GPU only (Apple M-series or NVIDIA) and stops if there is none.
  - Prints the time each epoch takes, saves the best model to best_model.pt
  - Evaluates once on the test folder and writes test_report.txt + confusion_matrix.csv

Quick first run (about a minute, just to check everything works):
    python train_bd3.py --data clean_bd3 --limit 40 --epochs 1
Full run:
    python train_bd3.py --data clean_bd3 --epochs 8
A newer network (needs pip install timm==1.0.19):
    python train_bd3.py --data data/v5 --arch dinov2_small --unfreeze 3 --lr 1e-3 --epochs 8 --balance --out runs/dino
Deeper fine-tuning of an already trained model, on larger images:
    python train_bd3.py --data data/v5 --init runs/v5/best_model.pt --unfreeze 3 --img-size 320 --lr 3e-4 --epochs 10 --balance --out runs/v5_tuned
"""
import argparse
import csv
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

import arch


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="folder containing train/ val/ test/")
    p.add_argument("--out", default="runs/bd3_resnet18", help="where to save results")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--arch", default="resnet18", choices=arch.NAMES, help="which network to train")
    p.add_argument("--img-size", type=int, help="larger keeps thin cracks visible but is slower (default 256, DINOv2 252)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--limit", type=int, default=0, help="use only N images per class (for a quick test)")
    p.add_argument("--workers", type=int, default=2, help="image-loading processes; use 0 if you see errors on Windows")
    p.add_argument("--no-pretrained", action="store_true", help="skip downloading ImageNet weights (testing only)")
    p.add_argument("--balance", action="store_true", help="give small classes more weight (use when class sizes differ a lot)")
    p.add_argument("--init", help="continue from this trained model (best_model.pt) instead of ImageNet weights")
    p.add_argument("--unfreeze", type=int, default=1, choices=[1, 2, 3, 4],
                   help="how many of the 4 blocks to train, counted from the end; earlier blocks learn more slowly")
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    a.img_size = a.img_size or (arch.DINO_SIZE if a.arch == "dinov2_small" else 256)
    return a


def limit_per_class(ds, n):
    """Keep at most n images of each class (used for quick test runs)."""
    if n <= 0:
        return ds
    counts, keep = {}, []
    for i, (_, label) in enumerate(ds.samples):
        counts[label] = counts.get(label, 0) + 1
        if counts[label] <= n:
            keep.append(i)
    return Subset(ds, keep)


def evaluate(model, loader, device, n_classes):
    """Returns accuracy and a confusion matrix (rows = true class, columns = predicted class)."""
    model.eval()
    cm = torch.zeros(n_classes, n_classes, dtype=torch.long)
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(device)).argmax(1).cpu()
            for t, p in zip(y, pred):
                cm[t, p] += 1
    return cm.diag().sum().item() / max(cm.sum().item(), 1), cm


def main():
    a = get_args()
    torch.manual_seed(a.seed)
    torch.set_num_threads(os.cpu_count() or 4)
    device = arch.pick_device()                         # GPU only: stops if there is none
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}   CPU threads: {torch.get_num_threads()}")

    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    # Training images are randomly blurred, re-lit and cropped, to look more like frames from a handheld video.
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(a.img_size, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.3),
        transforms.ToTensor(), norm])
    eval_tf = transforms.Compose([transforms.Resize((a.img_size, a.img_size)), transforms.ToTensor(), norm])

    data = Path(a.data)
    train_full = datasets.ImageFolder(data / "train", train_tf)
    val_full = datasets.ImageFolder(data / "val", eval_tf)
    test_full = datasets.ImageFolder(data / "test", eval_tf)
    classes = train_full.classes
    for d in (val_full, test_full):                   # a folder may lack some classes: number them as in training
        to_train = [classes.index(c) for c in d.classes]
        d.samples = [(p, to_train[t]) for p, t in d.samples]
    train_ds, val_ds, test_ds = (limit_per_class(d, a.limit) for d in (train_full, val_full, test_full))
    print(f"Classes: {classes}")
    print(f"Images -> train {len(train_ds)}, val {len(val_ds)}, test {len(test_ds)}")

    mk = lambda ds, shuffle: DataLoader(ds, batch_size=a.batch_size, shuffle=shuffle, num_workers=a.workers,
                                        persistent_workers=a.workers > 0)
    train_dl, val_dl, test_dl = mk(train_ds, True), mk(val_ds, False), mk(test_ds, False)

    model = arch.build(a.arch, len(classes), a.img_size, pretrained=not (a.no_pretrained or a.init))
    if a.init:
        start = torch.load(a.init, map_location="cpu")
        if list(start["classes"]) != classes:
            raise SystemExit(f"{a.init} was trained on other classes: {start['classes']}")
        if start.get("arch", "resnet18") != a.arch:
            raise SystemExit(f"{a.init} is a {start.get('arch', 'resnet18')} model. Add --arch {start.get('arch', 'resnet18')}")
        model.load_state_dict(start["model"])
        print(f"Continuing from {a.init}")
    groups, trained = arch.train_groups(model, a.arch, a.lr, a.unfreeze)     # everything else stays frozen
    model.to(device)
    print(f"Training {a.arch}: output layer + {', '.join(trained)}   image size {a.img_size}")

    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=1e-4)
    if a.arch == "resnet18":
        sched, per_step = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs), False
    else:                                             # transformers need a gentle start: 5% warm-up, then cosine
        total_steps = a.epochs * len(train_dl)
        warm = max(1, total_steps // 20)
        sched, per_step = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / warm) * 0.5 *
                                                            (1 + math.cos(math.pi * min(1.0, i / total_steps)))), True
    weight = None
    if a.balance:                                     # weight = 1 / sqrt(class size), scaled to average 1
        n = torch.bincount(torch.tensor(train_full.targets), minlength=len(classes)).float()
        weight = n.rsqrt() / n.rsqrt().mean()
        print("Class weights:", {c: round(w, 2) for c, w in zip(classes, weight.tolist())})
        weight = weight.to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)

    best = -1.0
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        # keep the frozen layers' batch-norm statistics fixed
        for name, m in model.named_modules():
            if isinstance(m, nn.BatchNorm2d) and not name.startswith(tuple(trained)):
                m.eval()
        total = 0.0
        for step, (x, y) in enumerate(train_dl, 1):
            opt.zero_grad()
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
            if per_step:
                sched.step()
            total += loss.item()
            if step % 20 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_dl)} loss {loss.item():.3f}", flush=True)
        if not per_step:
            sched.step()
        val_acc, _ = evaluate(model, val_dl, device, len(classes))
        print(f"Epoch {epoch}/{a.epochs}: train loss {total / len(train_dl):.3f}  val accuracy {val_acc:.3f}  "
              f"time {time.time() - t0:.0f}s", flush=True)
        if val_acc > best:
            best = val_acc
            torch.save({"model": model.state_dict(), "classes": classes, "img_size": a.img_size, "arch": a.arch}, out / "best_model.pt")

    # Final check on the test folder, using the best model by validation accuracy.
    model.load_state_dict(torch.load(out / "best_model.pt", map_location=device)["model"])
    test_acc, cm = evaluate(model, test_dl, device, len(classes))
    lines = [f"Test accuracy: {test_acc:.3f}  (best validation accuracy: {best:.3f})", "",
             f"{'class':14s}{'precision':>10s}{'recall':>10s}{'images':>8s}"]
    for i, c in enumerate(classes):
        tp, col, row = cm[i, i].item(), cm[:, i].sum().item(), cm[i].sum().item()
        lines.append(f"{c:14s}{tp / max(col, 1):10.2f}{tp / max(row, 1):10.2f}{row:8d}")
    report = "\n".join(lines)
    print("\n" + report)
    (out / "test_report.txt").write_text(report, encoding="utf-8")
    with open(out / "confusion_matrix.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["true \\ predicted"] + classes)
        for i, c in enumerate(classes):
            w.writerow([c] + cm[i].tolist())
    print(f"\nSaved to {out}/ : best_model.pt, test_report.txt, confusion_matrix.csv")


if __name__ == "__main__":      # this guard is required on Windows
    main()
