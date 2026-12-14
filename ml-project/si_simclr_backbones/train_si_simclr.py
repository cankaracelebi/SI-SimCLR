#!/usr/bin/env python3
"""
Fast, modular SI-SimCLR trainer for alternative backbones (ConvNeXt, ViT-S, ResNet, etc.),
trained either from scratch or fine-tuned from pretrained weights.

Preserves the exact SI-SimCLR protocol:
  - 8-connected adjacent-crop positive pairing within each 4x4 FOV grid (precomputed once)
  - Optional --negatives same_plate: every minibatch comes from one (experiment, plate), so the
    negatives share the anchor's plate and batch/plate signal does not help the loss
  - Exact simclr_acs augmentations (resize, H/V flip, 90-deg rotation, color jitter, grayscale)
  - MLP projection head (D -> D -> ReLU -> 128, L2-normalized) + SimCLRLoss (tau=0.1)

Modern training additions for ConvNeXt / ViT stability & speed:
  - AdamW (no weight decay on biases/LayerNorm/pos_embed), linear warmup + cosine schedule
  - Mixed precision (AMP) & gradient clipping
  - Optional --small-stem for ConvNeXt at 112x112 (2x2 stride-2 instead of 4x4 stride-4)
  - Optional --freeze-patch-proj for ViT from scratch (MoCo v3 stabilization)

After training, automatically extracts aligned embeddings in BOTH formats:
  - embeddings/SI_SimCLR_<exp_name>.csv  (file_name, img_code, emb0..emb{D-1})
  - embeddings/<exp_name>/latent_embeddings_train.pickle

Examples (run from repo root):
  # 1. ConvNeXt-Pico from scratch (112x112, 2x2 stem, 200 epochs)
  python experiments/si_simclr_backbones/train_si_simclr.py \
    --exp-name convnext_pico_scratch --backbone convnext_pico --small-stem \
    --img-size 112 --batch-size 128 --epochs 200 --lr 1e-3 --warmup-epochs 15

  # 2. ViT-S from scratch (112x112, patch 8 -> 196 tokens, frozen patch proj, 200 epochs)
  python experiments/si_simclr_backbones/train_si_simclr.py \
    --exp-name vits_p8_scratch --backbone vit_small_patch8_224 --freeze-patch-proj \
    --img-size 112 --batch-size 64 --epochs 200 --lr 3e-4 --warmup-epochs 30

  # 3. Pretrained DINO ViT-S/16 fine-tuned with SI-SimCLR (224x224, 50 epochs)
  python experiments/si_simclr_backbones/train_si_simclr.py \
    --exp-name vits16_dino_sisimclr --backbone vit_small_patch16_224.dino --pretrained \
    --img-size 224 --batch-size 64 --epochs 50 --lr 1e-4 --warmup-epochs 5
"""
import argparse
import json
import math
import os
import pickle
import random
import sys
import time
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
def extract_and_save_embeddings(model, dataset: FastAdjacentCropDataset, eval_transform, args, device):
    eval_ds = EvalCropDataset(dataset.paths, eval_transform)
    eval_loader = DataLoader(
        eval_ds, batch_size=args.batch_size * 2, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )
    model.eval()
    all_embs = []
    for imgs, _ in eval_loader:
        imgs = imgs.to(device, non_blocking=(device.type == "cuda"))
        with torch.amp.autocast(device_type=device.type, enabled=(args.amp and device.type == "cuda")):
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
    loader_kw = dict(
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )
    if args.negatives == "same_plate":
        sampler = SamePlateBatchSampler(dataset.df, args.batch_size, seed=args.seed)
        loader = DataLoader(dataset, batch_sampler=sampler, **loader_kw)
    else:
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, **loader_kw)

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
    print(f"[Model] {args.backbone} | dim={model.backbone_dim} | params={n_params:.2f}M (trainable={n_train:.2f}M) | device={device}", flush=True)

    criterion = SimCLRLoss(temperature=args.temperature).to(device)
    optimizer = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay, opt_name=args.optimizer)
    use_amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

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

    steps_per_epoch = min(len(loader), args.max_steps) if args.max_steps else len(loader)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch

    nn_queue = CrossGroupNNQueue(args.nnclr_queue_size, args.proj_dim, device) if args.nnclr != "none" else None

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.perf_counter()
        loss_sum = 0.0
        n_batches = 0

        for step_in_epoch, (img1, img2, plate_id, donor_id) in enumerate(loader):
            if args.max_steps and step_in_epoch >= args.max_steps:
                break
            global_step = epoch * steps_per_epoch + step_in_epoch
            cur_lr = update_lr(optimizer, global_step, total_steps, warmup_steps, args.lr)

            b = img1.size(0)
            inp = torch.cat([img1.unsqueeze(1), img2.unsqueeze(1)], dim=1).view(2 * b, *img1.shape[1:])
            inp = inp.to(device, non_blocking=(device.type == "cuda"))
            grp_id = (plate_id if args.nnclr == "cross_plate" else donor_id).to(device, non_blocking=(device.type == "cuda"))

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                out = model(inp).view(b, 2, -1)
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

            loss_sum += float(loss.item())
            n_batches += 1

        dt = time.perf_counter() - t0
        avg_loss = loss_sum / max(1, n_batches)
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
        extract_and_save_embeddings(model, dataset, eval_tf, args, device)

    try:
        from plot_training import plot_all
        plot_all()
    except Exception as e:
        print(f"[Plot] Skipped auto-plot: {e}", flush=True)


if __name__ == "__main__":
    main()
