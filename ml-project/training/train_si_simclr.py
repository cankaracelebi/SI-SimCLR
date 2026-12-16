#!/usr/bin/env python3
"""SI-SimCLR training for other backbones (ConvNeXt, ViT, ResNet) with pairing / negatives / NNCLR options.
Writes results/si_simclr_backbones/<exp>/ and embeddings/SI_SimCLR_<exp>.csv; the *.sh files hold the commands used."""
import argparse
import hashlib
import json
import math
import os
import pickle
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "SI-SimCLR"))

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
import timm

from losses.losses import SimCLRLoss


# Exact 8-connected adjacency map for the 4x4 crop grid (1..16)
ADJACENT_CROPS = {
    1:  [2, 5, 6],
    2:  [1, 3, 5, 6, 7],
    3:  [2, 4, 6, 7, 8],
    4:  [3, 7, 8],
    5:  [1, 2, 6, 9, 10],
    6:  [1, 2, 3, 5, 7, 9, 10, 11],
    7:  [2, 3, 4, 6, 8, 10, 11, 12],
    8:  [3, 4, 7, 11, 12],
    9:  [5, 6, 10, 13, 14],
    10: [5, 6, 7, 9, 11, 13, 14, 15],
    11: [6, 7, 8, 10, 12, 14, 15, 16],
    12: [7, 8, 11, 15, 16],
    13: [9, 10, 14],
    14: [9, 10, 11, 13, 15],
    15: [10, 11, 12, 14, 16],
    16: [11, 12, 15],
}


class Rotate90deg:
    def __init__(self, angles=(-90, 90, 180, -180)):
        self.angles = angles

    def __call__(self, x):
        return TF.rotate(x, random.choice(self.angles))


def build_transforms(img_size: int, normalize_imagenet: bool = False):
    train_ops = [
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.7),
        transforms.RandomVerticalFlip(p=0.7),
        transforms.RandomApply([Rotate90deg()], p=0.7),
        transforms.RandomApply(
            [transforms.ColorJitter(brightness=0.6, contrast=0.6, saturation=0.6, hue=0.2)],
            p=0.6,
        ),
        transforms.RandomGrayscale(p=0.6),
        transforms.ToTensor(),
    ]
    eval_ops = [
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ]
    if normalize_imagenet:
        norm = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        train_ops.append(norm)
        eval_ops.append(norm)
    return transforms.Compose(train_ops), transforms.Compose(eval_ops)


class FastAdjacentCropDataset(Dataset):
    """Precomputes positive-pair indices once for fast DataLoader workers."""

    def __init__(self, annotations_csv: Path, image_root: Path, transform, pairing: str = "adjacent_neighbors"):
        self.df = pd.read_csv(annotations_csv).reset_index(drop=True)
        # Support either Zenodo column names or repo column names
        rename_map = {"well_row": "row", "well_col": "col", "well_id": "well", "img_id": "img_code"}
        self.df = self.df.rename(columns={k: v for k, v in rename_map.items() if k in self.df.columns and v not in self.df.columns})

        self.image_root = Path(image_root)
        self.transform = transform
        self.pairing = pairing
        self.paths = [
            str(self.image_root / os.path.basename(str(p)))
            for p in self.df["img_code"].tolist()
        ]
        self.file_names = [os.path.splitext(os.path.basename(p))[0] for p in self.paths]

        # Technical / donor group IDs (integer-encoded; zero biological condition/mutation labels)
        plate_keys = self.df["experiment"].astype(str) + "_" + self.df["plate"].astype(str)
        self.plate_ids = pd.Categorical(plate_keys).codes.astype(np.int64)
        self.donor_ids = (
            pd.Categorical(self.df["cell_line"].astype(str)).codes.astype(np.int64)
            if "cell_line" in self.df.columns
            else np.zeros(len(self.df), dtype=np.int64)
        )

        # Precompute positive partner indices
        self.neighbors = [[] for _ in range(len(self.df))]
        if pairing == "adjacent_neighbors":
            grouped = self.df.groupby(["experiment", "plate", "row", "col", "fov"]).indices
            for _, idxs in grouped.items():
                crop_to_idx = {int(self.df.at[i, "crop"]): int(i) for i in idxs}
                for i in idxs:
                    c = int(self.df.at[i, "crop"])
                    self.neighbors[i] = [crop_to_idx[nc] for nc in ADJACENT_CROPS.get(c, []) if nc in crop_to_idx]
            n_isolated = sum(len(n) == 0 for n in self.neighbors)
            avg_deg = float(np.mean([len(n) for n in self.neighbors]))
            print(f"[Dataset] {len(self.df)} crops | avg adjacent neighbors: {avg_deg:.2f} | isolated (self-paired): {n_isolated}", flush=True)
        elif pairing == "same_well":
            # Pair with crops from a DIFFERENT FOV within the same (experiment, plate, row, col) well
            grouped = self.df.groupby(["experiment", "plate", "row", "col"]).indices
            for _, idxs in grouped.items():
                idxs_list = [int(i) for i in idxs]
                fovs = {int(i): self.df.at[i, "fov"] for i in idxs_list}
                for i in idxs_list:
                    other_fov = [j for j in idxs_list if fovs[j] != fovs[i]]
                    self.neighbors[i] = other_fov if other_fov else [j for j in idxs_list if j != i]
            avg_deg = float(np.mean([len(n) for n in self.neighbors]))
            print(f"[Dataset] {len(self.df)} crops | same_well cross-FOV partners avg: {avg_deg:.1f}", flush=True)

    def __len__(self):
        return len(self.paths)

    def _load_rgb(self, idx: int) -> Image.Image:
        with open(self.paths[idx], "rb") as f:
            return Image.open(f).convert("RGB")

    def __getitem__(self, idx: int):
        img1 = self._load_rgb(idx)
        if self.pairing in ("adjacent_neighbors", "same_well") and self.neighbors[idx]:
            nbr_idx = random.choice(self.neighbors[idx])
            img2 = self._load_rgb(nbr_idx)
        else:
            img2 = img1
        return self.transform(img1), self.transform(img2), int(self.plate_ids[idx]), int(self.donor_ids[idx])


class CrossGroupNNQueue:
    """FIFO memory queue for label-free cross-plate or cross-donor NNCLR positive mining."""

    def __init__(self, size: int, dim: int, device: torch.device):
        self.size = size
        self.feats = torch.zeros(size, dim, device=device)
        self.groups = torch.full((size,), -1, dtype=torch.long, device=device)
        self.ptr = 0
        self.filled = 0

    @torch.no_grad()
    def enqueue(self, z: torch.Tensor, g: torch.Tensor):
        z = F.normalize(z.detach().float(), dim=1)
        g = g.detach().long()
        b = z.size(0)
        if b >= self.size:
            self.feats.copy_(z[-self.size:])
            self.groups.copy_(g[-self.size:])
            self.ptr = 0
            self.filled = self.size
            return
        end = self.ptr + b
        if end <= self.size:
            self.feats[self.ptr:end] = z
            self.groups[self.ptr:end] = g
        else:
            first = self.size - self.ptr
            self.feats[self.ptr:] = z[:first]
            self.groups[self.ptr:] = g[:first]
            self.feats[: b - first] = z[first:]
            self.groups[: b - first] = g[first:]
        self.ptr = end % self.size
        self.filled = min(self.size, self.filled + b)

    @torch.no_grad()
    def query_cross_group(self, z: torch.Tensor, g: torch.Tensor):
        """Return nearest neighbor in queue with group != g[i], or None if unavailable."""
        if self.filled == 0:
            return None
        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            q_feats = self.feats[: self.filled].float()
            q_groups = self.groups[: self.filled]
            z_n = F.normalize(z.detach().float(), dim=1)
            sim = torch.matmul(z_n, q_feats.T)  # [B, filled] in fp32
            same_mask = g.unsqueeze(1) == q_groups.unsqueeze(0)
            if same_mask.all(dim=1).any():
                return None
            sim = sim.masked_fill(same_mask, -1e9)
            nn_idx = sim.argmax(dim=1)
            return q_feats[nn_idx].to(dtype=z.dtype)


class SamePlateBatchSampler(Sampler):
    """Yields minibatches drawn from a single (experiment, plate); incomplete batches are dropped."""

    def __init__(self, df: pd.DataFrame, batch_size: int, seed: int = 0):
        self.groups = [np.asarray(ix) for ix in df.groupby(["experiment", "plate"]).indices.values()]
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return sum(len(g) // self.batch_size for g in self.groups)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        batches = []
        for g in self.groups:
            perm = rng.permutation(g)
            n_full = len(perm) // self.batch_size
            batches += np.split(perm[: n_full * self.batch_size], n_full)
        for i in rng.permutation(len(batches)):
            yield batches[i].tolist()


class EvalCropDataset(Dataset):
    def __init__(self, paths, transform):
        self.paths = paths
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx: int):
        with open(self.paths[idx], "rb") as f:
            img = Image.open(f).convert("RGB")
        return self.transform(img), idx


class SISimCLRModel(nn.Module):
    def __init__(
        self,
        backbone_name: str,
        pretrained: bool = False,
        img_size: int = 112,
        proj_dim: int = 128,
        drop_path_rate: float = 0.1,
        small_stem: bool = False,
        freeze_patch_proj: bool = False,
    ):
        super().__init__()
        if backbone_name == "resnet18_cifar":
            from models.resnet_cifar import resnet18 as resnet18_cifar
            spec = resnet18_cifar(512)
            self.backbone = spec["backbone"]
            self.backbone_dim = spec["dim"]
        else:
            create_kwargs = dict(pretrained=pretrained, num_classes=0, drop_path_rate=drop_path_rate)
            # Pass img_size for ViT / Swin / transformer models that need dynamic grid size
            if any(k in backbone_name.lower() for k in ("vit", "swin", "eva", "deit", "beit")):
                create_kwargs["img_size"] = img_size
            try:
                self.backbone = timm.create_model(backbone_name, **create_kwargs)
            except TypeError:
                create_kwargs.pop("img_size", None)
                create_kwargs.pop("drop_path_rate", None)
                self.backbone = timm.create_model(backbone_name, **create_kwargs)

            # Optional smaller stem for ConvNeXt trained from scratch at 112x112
            if small_stem and not pretrained and "convnext" in backbone_name.lower():
                old_conv = self.backbone.stem[0]
                self.backbone.stem[0] = nn.Conv2d(
                    old_conv.in_channels,
                    old_conv.out_channels,
                    kernel_size=2,
                    stride=2,
                    bias=(old_conv.bias is not None),
                )
                print(f"[Model] Replaced ConvNeXt 4x4/4 stem with 2x2/2 stem for {img_size}x{img_size}", flush=True)

            # MoCo v3 stabilization trick for ViT from scratch: freeze random patch projection
            if freeze_patch_proj and hasattr(self.backbone, "patch_embed"):
                for p in self.backbone.patch_embed.parameters():
                    p.requires_grad = False
                print("[Model] Froze ViT patch_embed parameters (MoCo v3 stabilization)", flush=True)

            self.backbone_dim = self.backbone.num_features

        self.contrastive_head = nn.Sequential(
            nn.Linear(self.backbone_dim, self.backbone_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.backbone_dim, proj_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.backbone(x)
        z = self.contrastive_head(h)
        return F.normalize(z, dim=1)


def _gpu_adjust_hue(img: torch.Tensor, hue_factor: torch.Tensor) -> torch.Tensor:
    """Exact batched torchvision RGB->HSV->RGB hue shift on GPU."""
    r, g, b = img.unbind(dim=1)
    maxc = torch.maximum(torch.maximum(r, g), b)
    minc = torch.minimum(torch.minimum(r, g), b)
    eqc = maxc == minc
    cr = maxc - minc
    ones = torch.ones_like(maxc)
    s = cr / torch.where(eqc, ones, maxc)
    cr_div = torch.where(eqc, ones, cr)
    rc = (maxc - r) / cr_div
    gc = (maxc - g) / cr_div
    bc = (maxc - b) / cr_div
    hr = (maxc == r).float() * (bc - gc)
    hg = ((maxc == g) & (maxc != r)).float() * (2.0 + rc - bc)
    hb = ((maxc != g) & (maxc != r)).float() * (4.0 + gc - rc)
    h = (hr + hg + hb) / 6.0
    h = torch.where(eqc, torch.zeros_like(h), h)
    h = (h + hue_factor) % 1.0

    i = torch.floor(h * 6.0)
    f = (h * 6.0) - i
    i = i.to(torch.int32) % 6
    p = torch.clamp(maxc * (1.0 - s), 0.0, 1.0)
    q = torch.clamp(maxc * (1.0 - s * f), 0.0, 1.0)
    t = torch.clamp(maxc * (1.0 - s * (1.0 - f)), 0.0, 1.0)
    v = maxc

    r_out = torch.where(i == 0, v, torch.where(i == 1, q, torch.where(i == 2, p, torch.where(i == 3, p, torch.where(i == 4, t, v)))))
    g_out = torch.where(i == 0, t, torch.where(i == 1, v, torch.where(i == 2, v, torch.where(i == 3, q, torch.where(i == 4, p, p)))))
    b_out = torch.where(i == 0, p, torch.where(i == 1, p, torch.where(i == 2, t, torch.where(i == 3, v, torch.where(i == 4, v, q)))))
    return torch.stack((r_out, g_out, b_out), dim=1)


class GPUSimCLRAugment(nn.Module):
    """Exact vectorized GPU implementation of simclr_acs augmentations on pre-resized [0, 1] tensors."""

    def __init__(self, normalize_imagenet: bool = False):
        super().__init__()
        self.normalize_imagenet = normalize_imagenet
        if normalize_imagenet:
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, x_u8: torch.Tensor) -> torch.Tensor:
        # x_u8: (N, 3, H, W) uint8 on GPU -> float32 in [0, 1]
        x = x_u8.to(dtype=torch.float32).mul_(1.0 / 255.0)
        n = x.size(0)
        dev = x.device

        # RandomHorizontalFlip(p=0.7)
        hmask = torch.rand((n, 1, 1, 1), device=dev) < 0.7
        x = torch.where(hmask, x.flip(-1), x)

        # RandomVerticalFlip(p=0.7)
        vmask = torch.rand((n, 1, 1, 1), device=dev) < 0.7
        x = torch.where(vmask, x.flip(-2), x)

        # RandomApply([Rotate90deg((-90, 90, 180, -180))], p=0.7)
        # Matches exact probabilities: k=1 (0.175), k=3 (0.175), k=2 (0.35), k=0 (0.30)
        r = torch.rand((n, 1, 1, 1), device=dev)
        x = torch.where(
            r < 0.175,
            x.rot90(1, (-2, -1)),
            torch.where(
                r < 0.350,
                x.rot90(3, (-2, -1)),
                torch.where(r < 0.700, x.flip(-2, -1), x),
            ),
        )

        # RandomApply([ColorJitter(0.6, 0.6, 0.6, 0.2)], p=0.6)
        cj_mask = torch.rand((n, 1, 1, 1), device=dev) < 0.6
        bf = torch.where(cj_mask, torch.empty((n, 1, 1, 1), device=dev).uniform_(0.4, 1.6), 1.0)
        cf = torch.where(cj_mask, torch.empty((n, 1, 1, 1), device=dev).uniform_(0.4, 1.6), 1.0)
        sf = torch.where(cj_mask, torch.empty((n, 1, 1, 1), device=dev).uniform_(0.4, 1.6), 1.0)
        hf = torch.where(cj_mask.squeeze(1), torch.empty((n, 1, 1), device=dev).uniform_(-0.2, 0.2), 0.0)

        order = [0, 1, 2, 3]
        random.shuffle(order)
        for op in order:
            if op == 0:
                x = (x * bf).clamp_(0.0, 1.0)
            elif op == 1:
                gray = 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]
                mean_g = gray.mean(dim=(-2, -1), keepdim=True)
                x = (cf * x + (1.0 - cf) * mean_g).clamp_(0.0, 1.0)
            elif op == 2:
                gray = 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]
                x = (sf * x + (1.0 - sf) * gray).clamp_(0.0, 1.0)
            else:
                x = _gpu_adjust_hue(x, hf)

        # RandomGrayscale(p=0.6)
        gmask = torch.rand((n, 1, 1, 1), device=dev) < 0.6
        gray = (0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]).expand_as(x)
        x = torch.where(gmask, gray, x)

        if self.normalize_imagenet:
            x = (x - self.mean) / self.std
        return x


def load_or_build_image_cache(paths, img_size: int, cache_dir: Path, num_threads: int = 32) -> np.ndarray:
    """Decode & resize all crops once (exact PIL Resize) and cache as uint8 (N, 3, H, W)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    sig_str = f"{img_size}|{len(paths)}|{paths[0]}|{paths[-1]}"
    sig = hashlib.sha1(sig_str.encode("utf-8")).hexdigest()[:12]
    cache_path = cache_dir / f"crops_rgb_{img_size}_{sig}.npy"

    if cache_path.is_file():
        t0 = time.perf_counter()
        arr = np.load(cache_path)
        if arr.shape == (len(paths), 3, img_size, img_size) and arr.dtype == np.uint8:
            print(f"[Cache] Loaded {arr.shape} ({arr.nbytes/1e6:.1f} MB) from {cache_path} in {time.perf_counter()-t0:.2f}s", flush=True)
            return arr

    t0 = time.perf_counter()
    resize_op = transforms.Resize((img_size, img_size))
    out = np.empty((len(paths), 3, img_size, img_size), dtype=np.uint8)

    def _load_one(i_path):
        idx, path = i_path
        with open(path, "rb") as f:
            im = Image.open(f).convert("RGB")
        im = resize_op(im)
        out[idx] = np.transpose(np.asarray(im, dtype=np.uint8), (2, 0, 1))

    n_workers = min(max(1, num_threads), os.cpu_count() or 8)
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        list(pool.map(_load_one, enumerate(paths)))

    tmp_path = cache_dir / f".tmp_{os.getpid()}_{cache_path.name}"
    with open(tmp_path, "wb") as f:
        np.save(f, out)
    os.replace(tmp_path, cache_path)
    print(f"[Cache] Built {out.shape} ({out.nbytes/1e6:.1f} MB) -> {cache_path} in {time.perf_counter()-t0:.2f}s", flush=True)
    return out


def build_neighbor_table(neighbors, pairing: str, device: torch.device):
    """Pack per-crop adjacent neighbor indices into dense GPU tensors for O(1) vectorized pairing."""
    n = len(neighbors)
    if pairing not in ("adjacent_neighbors", "same_well"):
        nbr_table = torch.arange(n, dtype=torch.long, device=device).unsqueeze(1)
        nbr_counts = torch.ones(n, dtype=torch.long, device=device)
        return nbr_table, nbr_counts

    max_deg = max(1, max(len(x) for x in neighbors))
    table = np.zeros((n, max_deg), dtype=np.int64)
    counts = np.zeros(n, dtype=np.int64)
    for i, nbrs in enumerate(neighbors):
        if nbrs:
            table[i, :len(nbrs)] = nbrs
            counts[i] = len(nbrs)
        else:
            table[i, 0] = i
            counts[i] = 1
    return torch.from_numpy(table).to(device), torch.from_numpy(counts).to(device)

def build_optimizer(model: nn.Module, lr: float, weight_decay: float, opt_name: str = "adamw"):
    if opt_name == "adam":
        return torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=weight_decay,
        )
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower() or "pos_embed" in name or "cls_token" in name or "gamma" in name:
            no_decay.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
    )


def update_lr(optimizer, step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float = 1e-6):
    if warmup_steps > 0 and step < warmup_steps:
        lr = base_lr * float(step + 1) / float(warmup_steps)
    else:
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    return lr


@torch.no_grad()
def extract_and_save_embeddings(
    model,
    dataset: FastAdjacentCropDataset,
    eval_transform,
    args,
    device,
    amp_dtype=torch.float16,
    gpu_images: torch.Tensor = None,
    channels_last: bool = False,
):
    model.eval()
    all_embs = []
    use_amp = args.amp and device.type == "cuda"
    eval_bs = args.batch_size * 2

    if gpu_images is not None:
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1) if args.pretrained else None
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1) if args.pretrained else None
        for start in range(0, gpu_images.size(0), eval_bs):
            imgs = gpu_images[start:start + eval_bs].to(dtype=torch.float32).mul_(1.0 / 255.0)
            if args.pretrained:
                imgs = (imgs - mean) / std
            if channels_last:
                imgs = imgs.to(memory_format=torch.channels_last)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                feats = model.encode(imgs)
            all_embs.append(feats.float().cpu().numpy())
    else:
        eval_ds = EvalCropDataset(dataset.paths, eval_transform)
        eval_loader = DataLoader(
            eval_ds, batch_size=eval_bs, shuffle=False,
            num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
        )
        for imgs, _ in eval_loader:
            imgs = imgs.to(device, non_blocking=(device.type == "cuda"))
            if channels_last:
                imgs = imgs.to(memory_format=torch.channels_last)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                feats = model.encode(imgs)
            all_embs.append(feats.float().cpu().numpy())

    embs = np.concatenate(all_embs, axis=0)
    assert embs.shape[0] == len(dataset), f"Row mismatch: {embs.shape[0]} vs {len(dataset)}"
    assert not np.isnan(embs).any(), "NaNs detected in extracted embeddings!"

    emb_dir = REPO_ROOT / "embeddings"
    pkl_dir = emb_dir / args.exp_name
    pkl_dir.mkdir(parents=True, exist_ok=True)
    pkl_path = pkl_dir / "latent_embeddings_train.pickle"
    with open(pkl_path, "wb") as f:
        pickle.dump(embs, f, protocol=pickle.HIGHEST_PROTOCOL)

    csv_path = emb_dir / f"SI_SimCLR_{args.exp_name}.csv"
    emb_cols = {f"emb{i}": embs[:, i] for i in range(embs.shape[1])}
    out_df = pd.DataFrame({"file_name": dataset.file_names, "img_code": dataset.df["img_code"].tolist(), **emb_cols})
    out_df.to_csv(csv_path, index=False)
    print(f"[Extract] Saved {embs.shape} -> {csv_path} and {pkl_path}", flush=True)

def main():
    parser = argparse.ArgumentParser(description="Train SI-SimCLR with alternative backbones")
    parser.add_argument("--exp-name", type=str, required=True)
    parser.add_argument("--backbone", type=str, default="convnext_pico")
    parser.add_argument("--pretrained", action="store_true", help="Start from ImageNet/DINO pretrained weights")
    parser.add_argument("--small-stem", action="store_true", help="ConvNeXt 2x2/2 stem for 112x112 from-scratch runs")
    parser.add_argument("--freeze-patch-proj", action="store_true", help="Freeze ViT patch_embed (MoCo v3 trick)")
    parser.add_argument("--pairing", type=str, choices=["adjacent_neighbors", "same_well", "augmentations"], default="adjacent_neighbors")
    parser.add_argument("--negatives", type=str, choices=["global", "same_plate"], default="global",
                        help="same_plate: build each minibatch from one (experiment, plate)")
    parser.add_argument("--nnclr", type=str, choices=["none", "cross_plate", "cross_donor"], default="none",
                        help="Mix adjacent-crop positives with nearest-neighbor positives from a different plate or donor")
    parser.add_argument("--nnclr-weight", type=float, default=0.5, help="Weight on cross-group NNCLR loss term")
    parser.add_argument("--nnclr-warmup", type=int, default=20, help="Epochs of pure SI-SimCLR before enabling NNCLR")
    parser.add_argument("--nnclr-queue-size", type=int, default=4096, help="FIFO queue size for cross-group NNCLR")
    parser.add_argument("--annotations", type=str, default=str(REPO_ROOT / "data" / "annotations_processed_crops.csv"))
    parser.add_argument("--image-root", type=str, default=str(REPO_ROOT / "data" / "processed_crops" / "images"))
    parser.add_argument("--img-size", type=int, default=112)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--warmup-epochs", type=int, default=15)
    parser.add_argument("--optimizer", type=str, choices=["adamw", "adam"], default="adamw")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--drop-path", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--proj-dim", type=int, default=128)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--amp-dtype", type=str, choices=["fp16", "bf16"], default="fp16")
    parser.add_argument("--channels-last", action="store_true", help="Use NHWC channels_last memory format on CUDA")
    parser.add_argument("--compile", type=str, default="none",
                        choices=["none", "default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"],
                        help="Optional torch.compile mode for the model")
    parser.add_argument("--gpu-cache", action="store_true", help="Pre-resize & cache all crops in GPU VRAM + GPU batched augmentations")
    parser.add_argument("--cache-dir", type=str, default=str(REPO_ROOT / "data" / "processed_crops" / ".cache"))
    parser.add_argument("--skip-plot", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="Force CPU (for dry-run testing)")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional cap on steps/epoch (for smoke tests)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-extract", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available() and not args.cpu:
        torch.cuda.manual_seed_all(args.seed)
        device = torch.device("cuda")
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device("cpu")

    out_dir = REPO_ROOT / "results" / "si_simclr_backbones" / args.exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    train_tf, eval_tf = build_transforms(args.img_size, normalize_imagenet=args.pretrained)
    dataset = FastAdjacentCropDataset(Path(args.annotations), Path(args.image_root), train_tf, pairing=args.pairing)
    sampler = SamePlateBatchSampler(dataset.df, args.batch_size, seed=args.seed) if args.negatives == "same_plate" else None
    use_gpu_cache = args.gpu_cache and device.type == "cuda"
    gpu_images = None
    if use_gpu_cache:
        # All crops pre-resized in VRAM; pairing, sampling and augmentations run on the GPU (no DataLoader)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        gpu_images = torch.from_numpy(load_or_build_image_cache(dataset.paths, args.img_size, Path(args.cache_dir))).to(device)
        nbr_table, nbr_counts = build_neighbor_table(dataset.neighbors, args.pairing, device)
        gpu_aug = GPUSimCLRAugment(normalize_imagenet=args.pretrained).to(device)
        plate_ids_gpu = torch.from_numpy(dataset.plate_ids).to(device)
        donor_ids_gpu = torch.from_numpy(dataset.donor_ids).to(device)
        loader = None
        steps_full = len(sampler) if sampler is not None else gpu_images.size(0) // args.batch_size
    else:
        loader_kw = dict(
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(args.num_workers > 0),
        )
        if sampler is not None:
            loader = DataLoader(dataset, batch_sampler=sampler, **loader_kw)
        else:
            loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, **loader_kw)
        steps_full = len(loader)

    def gpu_index_batches():
        if sampler is not None:
            for idxs in sampler:
                yield torch.as_tensor(idxs, dtype=torch.long, device=device)
        else:
            perm = torch.randperm(gpu_images.size(0), device=device)
            for k in range(gpu_images.size(0) // args.batch_size):
                yield perm[k * args.batch_size:(k + 1) * args.batch_size]

    model = SISimCLRModel(
        backbone_name=args.backbone,
        pretrained=args.pretrained,
        img_size=args.img_size,
        proj_dim=args.proj_dim,
        drop_path_rate=args.drop_path,
        small_stem=args.small_stem,
        freeze_patch_proj=args.freeze_patch_proj,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    use_channels_last = args.channels_last and device.type == "cuda"
    if use_channels_last:
        model = model.to(memory_format=torch.channels_last)
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    print(f"[Model] {args.backbone} | dim={model.backbone_dim} | params={n_params:.2f}M (trainable={n_train:.2f}M) | device={device} "
          f"| amp={args.amp_dtype if args.amp else 'off'} | cl={use_channels_last} | compile={args.compile} | gpu_cache={use_gpu_cache}", flush=True)

    criterion = SimCLRLoss(temperature=args.temperature).to(device)
    optimizer = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay, opt_name=args.optimizer)
    use_amp = args.amp and device.type == "cuda"
    fp16_amp = use_amp and amp_dtype == torch.float16   # bf16 needs no GradScaler and keeps the loss in fp32
    scaler = torch.amp.GradScaler("cuda", enabled=fp16_amp)

    ckpt_path = out_dir / "checkpoint_last.pt"
    start_epoch = 0
    history = []
    if args.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        history = ckpt.get("history", [])
        print(f"[Resume] Resuming from epoch {start_epoch}", flush=True)

    train_model = torch.compile(model, mode=args.compile) if (args.compile != "none" and device.type == "cuda") else model

    steps_per_epoch = min(steps_full, args.max_steps) if args.max_steps else steps_full
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch

    nn_queue = CrossGroupNNQueue(args.nnclr_queue_size, args.proj_dim, device) if args.nnclr != "none" else None

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.perf_counter()
        loss_sum = torch.zeros((), device=device)
        n_batches = 0

        for step_in_epoch, batch in enumerate(gpu_index_batches() if use_gpu_cache else loader):
            if args.max_steps and step_in_epoch >= args.max_steps:
                break
            global_step = epoch * steps_per_epoch + step_in_epoch
            cur_lr = update_lr(optimizer, global_step, total_steps, warmup_steps, args.lr)

            if use_gpu_cache:
                idx1 = batch
                b = idx1.numel()
                slot = (torch.rand(b, device=device) * nbr_counts[idx1]).long()
                idx2 = nbr_table[idx1, torch.minimum(slot, nbr_counts[idx1] - 1)]
                inp = gpu_aug(gpu_images[torch.stack((idx1, idx2), dim=1).reshape(2 * b)])
                grp_id = (plate_ids_gpu if args.nnclr == "cross_plate" else donor_ids_gpu)[idx1]
            else:
                img1, img2, plate_id, donor_id = batch
                b = img1.size(0)
                inp = torch.cat([img1.unsqueeze(1), img2.unsqueeze(1)], dim=1).view(2 * b, *img1.shape[1:])
                inp = inp.to(device, non_blocking=(device.type == "cuda"))
                grp_id = (plate_id if args.nnclr == "cross_plate" else donor_id).to(device, non_blocking=(device.type == "cuda"))
            if use_channels_last:
                inp = inp.to(memory_format=torch.channels_last)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = train_model(inp).view(b, 2, -1)
            if not fp16_amp:
                out = out.float()
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=fp16_amp):
                loss = criterion(out)
                if nn_queue is not None and epoch >= args.nnclr_warmup:
                    z_nn = nn_queue.query_cross_group(out[:, 1], grp_id)
                    if z_nn is not None:
                        out_nn = torch.stack([out[:, 0], z_nn], dim=1)
                        loss = (1.0 - args.nnclr_weight) * loss + args.nnclr_weight * criterion(out_nn)

            if nn_queue is not None:
                nn_queue.enqueue(out[:, 1], grp_id)

            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            loss_sum += loss.detach().float()
            n_batches += 1

        dt = time.perf_counter() - t0
        avg_loss = float(loss_sum.item()) / max(1, n_batches)
        if not math.isfinite(avg_loss):
            raise RuntimeError(f"Non-finite loss detected at epoch {epoch+1}: {avg_loss}")
        history.append({"epoch": epoch, "loss": avg_loss, "lr": cur_lr, "sec": round(dt, 2)})
        print(f"Epoch [{epoch+1:03d}/{args.epochs:03d}] loss={avg_loss:.4f} lr={cur_lr:.2e} time={dt:.1f}s", flush=True)

        pd.DataFrame(history).to_csv(out_dir / "losses_train.csv", index=False)
        if (epoch + 1) % 10 == 0 or (epoch + 1) == args.epochs:
            torch.save(
                {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scaler": scaler.state_dict(), "history": history, "args": vars(args)},
                ckpt_path,
            )

    if not args.skip_extract:
        extract_and_save_embeddings(model, dataset, eval_tf, args, device, amp_dtype=amp_dtype,
                                    gpu_images=gpu_images, channels_last=use_channels_last)

    if not args.skip_plot:
        try:
            sys.path.insert(0, str(REPO_ROOT / "ml-project" / "figures"))
            from plot_training import plot_all
            plot_all()
        except Exception as e:
            print(f"[Plot] Skipped auto-plot: {e}", flush=True)


if __name__ == "__main__":
    main()
