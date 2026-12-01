"""Evaluation: confusion matrix, per-class report, latency benchmark."""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import classification_report, confusion_matrix

from dataset import build_dataloaders
from model import build_model


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    for images, labels in loader:
        outputs = model(images.to(device))
        y_pred.extend(outputs.argmax(1).cpu().numpy().tolist())
        y_true.extend(labels.numpy().tolist())
    return np.array(y_true), np.array(y_pred)


def plot_confusion(cm, class_names, path, normalize=True):
    if normalize:
        cm = cm.astype(float) / np.clip(cm.sum(axis=1, keepdims=True), 1e-9, None)
    n = len(class_names)
    fig, ax = plt.subplots(figsize=(max(6, n * 0.45), max(5, n * 0.4)))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalize else cm.max())
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=90, fontsize=7)
    ax.set_yticklabels(class_names, fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Normalised confusion matrix" if normalize else "Confusion matrix")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_history(history_path, out_path):
    if not os.path.exists(history_path):
        return
    with open(history_path) as f:
        hist = json.load(f)
    epochs = [h["epoch"] for h in hist]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [h["train_loss"] for h in hist], label="train")
    axes[0].plot(epochs, [h["val_loss"] for h in hist], label="val")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].legend(); axes[0].grid(alpha=.3)
    axes[1].plot(epochs, [h["train_acc"] for h in hist], label="train")
    axes[1].plot(epochs, [h["val_acc"] for h in hist], label="val")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy"); axes[1].legend(); axes[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)


def benchmark_latency(model, device, image_size, runs=100):
    model.eval()
    x = torch.randn(1, 3, image_size, image_size, device=device)
    with torch.no_grad():
        for _ in range(20):
            model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        import time
        t0 = time.time()
        for _ in range(runs):
            model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.time() - t0
    ms = elapsed / runs * 1000
    return {"latency_ms": ms, "fps": 1000.0 / ms}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    out_dir = cfg["output"]["dir"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    _, val_loader, test_loader, class_names = build_dataloaders(cfg)
    loader = test_loader if (args.split == "test" and test_loader is not None) else val_loader
    if args.split == "test" and test_loader is None:
        print("No test split found; evaluating on val instead.")

    ckpt_path = os.path.join(out_dir, "best_model.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"No checkpoint at {ckpt_path}. Run src/train.py first.")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    # The checkpoint is the source of truth for the label set; rebuilding from the
    # current directory listing would fail cryptically if the dataset changed.
    trained_classes = ckpt["classes"]
    if list(trained_classes) != list(class_names):
        raise ValueError(
            "Dataset classes do not match the trained model.\n"
            f"  trained on ({len(trained_classes)}): {list(trained_classes)}\n"
            f"  found now ({len(class_names)}): {list(class_names)}\n"
            "Point the config at the dataset used for training, or retrain."
        )

    model, _ = build_model(ckpt["model_name"], len(trained_classes), pretrained=False,
                           dropout=ckpt.get("dropout", cfg["model"]["dropout"]))
    model.load_state_dict(ckpt["model_state"])
    model.to(device)

    y_true, y_pred = collect_predictions(model, loader, device)

    # Pass an explicit label list. Without it sklearn infers labels from the data,
    # so any class absent from this split would shrink the matrix and desynchronise
    # it from class_names (and make classification_report raise).
    all_labels = list(range(len(class_names)))

    report = classification_report(y_true, y_pred, labels=all_labels,
                                   target_names=class_names,
                                   digits=4, zero_division=0)
    print(report)
    with open(os.path.join(out_dir, f"classification_report_{args.split}.txt"), "w") as f:
        f.write(report)

    cm = confusion_matrix(y_true, y_pred, labels=all_labels)
    np.savetxt(os.path.join(out_dir, f"confusion_matrix_{args.split}.csv"), cm,
               fmt="%d", delimiter=",")
    plot_confusion(cm, class_names, os.path.join(out_dir, f"confusion_matrix_{args.split}.png"))
    plot_history(os.path.join(out_dir, "history.json"),
                 os.path.join(out_dir, "training_curves.png"))

    bench = benchmark_latency(model, device, cfg["data"]["image_size"])
    bench["device"] = device
    bench["accuracy"] = float((y_true == y_pred).mean())
    print(f"Accuracy {bench['accuracy']:.4f} | "
          f"{bench['latency_ms']:.2f} ms/image | {bench['fps']:.1f} FPS on {device}")
    with open(os.path.join(out_dir, f"benchmark_{args.split}.json"), "w") as f:
        json.dump(bench, f, indent=2)


if __name__ == "__main__":
    main()
