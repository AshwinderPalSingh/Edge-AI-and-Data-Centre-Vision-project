"""Dataset and transform construction for the classification project."""

import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_transforms(cfg, train):
    size = cfg["data"]["image_size"]
    aug = cfg["augment"]

    if not train:
        return transforms.Compose([
            transforms.Resize(int(size * 1.14)),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    ops = []
    if aug["random_resized_crop"]:
        ops.append(transforms.RandomResizedCrop(size, scale=(0.7, 1.0)))
    else:
        ops.append(transforms.Resize((size, size)))
    if aug["hflip"]:
        ops.append(transforms.RandomHorizontalFlip())
    if aug["rotation"]:
        ops.append(transforms.RandomRotation(aug["rotation"]))
    if aug["color_jitter"]:
        j = aug["color_jitter"]
        ops.append(transforms.ColorJitter(brightness=j, contrast=j, saturation=j))
    ops += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(ops)


def build_dataloaders(cfg):
    """Returns (train_loader, val_loader, test_loader_or_None, class_names)."""
    root = cfg["data"]["root"]
    bs = cfg["train"]["batch_size"]
    nw = cfg["data"]["num_workers"]

    train_dir = os.path.join(root, "train")
    val_dir = os.path.join(root, "val")
    test_dir = os.path.join(root, "test")

    if not os.path.isdir(train_dir):
        raise FileNotFoundError(
            f"Expected '{train_dir}'. Dataset must be root/train/<class>/*.jpg"
        )

    train_tf = build_transforms(cfg, train=True)
    eval_tf = build_transforms(cfg, train=False)

    if os.path.isdir(val_dir):
        train_ds = datasets.ImageFolder(train_dir, train_tf)
        val_ds = datasets.ImageFolder(val_dir, eval_tf)
        class_names = train_ds.classes
    else:
        # Split train into train/val. Two dataset objects so transforms differ.
        full_train = datasets.ImageFolder(train_dir, train_tf)
        full_eval = datasets.ImageFolder(train_dir, eval_tf)
        class_names = full_train.classes

        n_total = len(full_train)
        n_val = max(1, int(n_total * cfg["data"]["val_split"])) if n_total > 1 else 0
        gen = torch.Generator().manual_seed(cfg["train"]["seed"])
        perm = torch.randperm(n_total, generator=gen).tolist()
        val_idx, train_idx = perm[:n_val], perm[n_val:]

        train_ds = torch.utils.data.Subset(full_train, train_idx)
        val_ds = torch.utils.data.Subset(full_eval, val_idx)

    test_ds = datasets.ImageFolder(test_dir, eval_tf) if os.path.isdir(test_dir) else None

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw,
                              pin_memory=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw,
                            pin_memory=True)
    test_loader = (DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=nw,
                              pin_memory=True) if test_ds else None)

    return train_loader, val_loader, test_loader, class_names
