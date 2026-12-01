"""Training entry point for Project 1 (image classification).

Usage (Kaggle):
    python src/train.py --config configs/config.yaml
"""

import argparse
import json
import os
import time

import torch
import torch.nn as nn
import yaml

from dataset import build_dataloaders, set_seed
from model import build_model, count_parameters, set_backbone_frozen


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        outputs = model(images)
        loss_sum += criterion(outputs, labels).item() * labels.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    if total == 0:
        raise RuntimeError("Evaluation loader is empty. Check the dataset split.")
    return loss_sum / total, correct / total


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, use_amp):
    model.train()
    loss_sum, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device, enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, labels)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        loss_sum += loss.item() * labels.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return loss_sum / total, correct / total


def build_optimizer(model, cfg, head_prefix, backbone_trainable):
    tcfg = cfg["train"]
    head_params = [p for n, p in model.named_parameters() if n.startswith(head_prefix)]
    groups = [{"params": head_params, "lr": tcfg["lr"]}]

    if backbone_trainable:
        bb_params = [p for n, p in model.named_parameters()
                     if not n.startswith(head_prefix) and p.requires_grad]
        groups.append({"params": bb_params, "lr": tcfg["backbone_lr"]})

    return torch.optim.AdamW(groups, weight_decay=tcfg["weight_decay"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["train"]["seed"])

    out_dir = cfg["output"]["dir"]
    os.makedirs(out_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = bool(cfg["train"]["amp"]) and device == "cuda"
    print(f"Device: {device} | AMP: {use_amp}")

    train_loader, val_loader, test_loader, class_names = build_dataloaders(cfg)
    num_classes = len(class_names)
    if len(train_loader) == 0 or len(val_loader) == 0:
        raise RuntimeError(
            f"Empty split: train batches={len(train_loader)}, val batches={len(val_loader)}. "
            "The dataset is too small for the configured batch_size / val_split."
        )
    print(f"Classes ({num_classes}): {class_names}")
    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    with open(os.path.join(out_dir, "classes.json"), "w") as f:
        json.dump(class_names, f, indent=2)

    model, head_prefix = build_model(
        cfg["model"]["name"], num_classes,
        cfg["model"]["pretrained"], cfg["model"]["dropout"],
    )
    model.to(device)

    freeze_epochs = cfg["train"]["freeze_epochs"]
    set_backbone_frozen(model, head_prefix, frozen=freeze_epochs > 0)
    total_p, trainable_p = count_parameters(model)
    print(f"Parameters: total={total_p:,} trainable={trainable_p:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["train"]["label_smoothing"])
    optimizer = build_optimizer(model, cfg, head_prefix, backbone_trainable=freeze_epochs == 0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["train"]["epochs"])
    scaler = torch.amp.GradScaler(device, enabled=use_amp)

    history = []
    best_acc, best_epoch, patience = -1.0, -1, 0   # -1 so epoch 1 always saves
    ckpt_path = os.path.join(out_dir, "best_model.pt")

    for epoch in range(cfg["train"]["epochs"]):
        # Phase switch: unfreeze the backbone and rebuild the optimizer.
        if epoch == freeze_epochs and freeze_epochs > 0:
            print(f"--- Unfreezing backbone at epoch {epoch} ---")
            set_backbone_frozen(model, head_prefix, frozen=False)
            optimizer = build_optimizer(model, cfg, head_prefix, backbone_trainable=True)
            remaining = max(1, cfg["train"]["epochs"] - epoch)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=remaining)
            _, trainable_p = count_parameters(model)
            print(f"Trainable parameters now: {trainable_p:,}")

        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer,
                                          scaler, device, use_amp)
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        dt = time.time() - t0

        history.append({"epoch": epoch + 1, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc, "seconds": dt})
        print(f"Epoch {epoch+1:02d}/{cfg['train']['epochs']} | "
              f"train_loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val_loss {va_loss:.4f} acc {va_acc:.4f} | {dt:.1f}s")

        if va_acc > best_acc:
            best_acc, best_epoch, patience = va_acc, epoch + 1, 0
            torch.save({"model_state": model.state_dict(),
                        "classes": class_names,
                        "model_name": cfg["model"]["name"],
                        "image_size": cfg["data"]["image_size"],
                        "dropout": cfg["model"]["dropout"],
                        "val_acc": va_acc}, ckpt_path)
            print(f"  saved new best (val_acc={va_acc:.4f})")
        else:
            patience += 1
            if patience >= cfg["train"]["early_stop_patience"]:
                print(f"Early stopping at epoch {epoch+1}")
                break

    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nBest val accuracy {best_acc:.4f} at epoch {best_epoch}")

    if test_loader is not None:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        te_loss, te_acc = evaluate(model, test_loader, criterion, device)
        print(f"Test loss {te_loss:.4f} | Test accuracy {te_acc:.4f}")
        with open(os.path.join(out_dir, "test_metrics.json"), "w") as f:
            json.dump({"test_loss": te_loss, "test_acc": te_acc}, f, indent=2)


if __name__ == "__main__":
    main()
