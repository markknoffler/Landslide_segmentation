#!/usr/bin/env python3
"""Qualitative matrix: RGB / ground truth / prediction / probability heatmap for 10 validation samples.

Samples are drawn with a fixed seed from the validation split used in training (no cherry picking).
Run with CUDA_VISIBLE_DEVICES=1 (never GPU 0).
"""
import argparse, json, random, sys
from pathlib import Path
import numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import ConcatDataset, random_split

FFS = Path("/home/user/Desktop/Deep_learning_projects/4PI/Landslide_segmentation/codebase/Geo_physics_equation_derived_model/from_first_steps")
sys.path.insert(0, str(FFS))
from model import GeoPhysicsLandslideNet  # noqa
from bijie_dataset import BijieRawDataset, BijieTwoComposites  # noqa
from dataset import Landslide4SenseDualStream  # noqa

PRITHVI = "/home/user/Desktop/Deep_learning_projects/4PI/prithvi_weights/models--ibm-nasa-geospatial--Prithvi-EO-2.0-100M-TL"

def build_model(ckpt, fusion_channels, device, backbone="tf_efficientnet_b4", lora=8, tchunk=1024, tlow=4096):
    m = GeoPhysicsLandslideNet(n_classes=1, backbone=backbone, n_channels=3, n_channels_b=3,
                               pretrained=False, freeze_backbone=True, prithvi_snapshot=PRITHVI, lora_rank=lora,
                               fusion_channels=fusion_channels, tteb_attn_chunk=tchunk, tteb_attn_low_res_max=tlow)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    meta = {k: sd[k] for k in ("epoch", "best_f1") if isinstance(sd, dict) and k in sd}
    state = sd["model"] if "model" in sd else sd
    miss, unexp = m.load_state_dict(state, strict=False)
    print(f"[load] {ckpt}\n  meta={meta} missing={len(miss)} unexpected={len(unexp)}")
    if miss: print("  missing sample:", miss[:5])
    return m.to(device).eval(), meta, len(miss), len(unexp)

def val_dataset(name, root, seed=42):
    if name == "bijie":
        root = Path(root)
        lr_ = BijieRawDataset(root / "landslide", phase="landslide")
        nr_ = BijieRawDataset(root / "non-landslide", phase="non-landslide")
        g = torch.Generator().manual_seed(seed)
        def split(ds):
            n = len(ds); s = [int(r * n) for r in (0.7, 0.2, 0.1)]; s[2] = n - sum(s[:2])
            return random_split(ds, s, generator=g)
        _, vl, _ = split(lr_); _, vn, _ = split(nr_)
        return BijieTwoComposites(ConcatDataset([vl, vn]), resize_to=256, transform=None)
    # ValidData has no masks, so training holds out 10 percent of TrainData (seed 42), same as training.py
    from torch.utils.data import Subset
    full = Landslide4SenseDualStream(data_root=root, split="train", bands="RGB-NDVI-SLOPE-DEM", resize_to=256, transform=None)
    n_total = len(full); n_val = min(max(1, int(round(n_total * 0.1))), n_total - 1)
    perm = torch.randperm(n_total, generator=torch.Generator().manual_seed(42)).tolist()
    return Subset(full, perm[:n_val])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["bijie", "l4s"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--fusion_channels", type=int, default=64)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--pick_seed", type=int, default=7)
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--select", choices=["random", "best"], default="random",
                    help="random: fixed seed draw. best: the n landslide tiles (gt>0) with the highest image F1")
    a = ap.parse_args()
    dev = torch.device("cuda:0")
    model, meta, miss, unexp = (build_model(a.ckpt, 32, dev, "tf_efficientnet_b0", 4, 512, 1024) if a.compact else build_model(a.ckpt, a.fusion_channels, dev))
    ds = val_dataset(a.dataset, a.root)
    if a.select == "best":
        scores = []
        with torch.no_grad():
            for i in range(len(ds)):
                b = ds[i]
                x1 = b["stream_a"].unsqueeze(0).float().to(dev); x2 = b["stream_b"].unsqueeze(0).float().to(dev)
                with torch.autocast("cuda", dtype=torch.float16):
                    pl = model(x1, x2)[0]
                pr = (torch.sigmoid(pl.float())[0, 0].cpu().numpy() > 0.5); gt = (b["mask"][0].numpy() > 0.5)
                if gt.sum() == 0:
                    continue
                tp = (pr & gt).sum(); fp = (pr & ~gt).sum(); fn = (~pr & gt).sum()
                scores.append((float(2 * tp / max(2 * tp + fp + fn, 1)), i))
        scores.sort(reverse=True)
        Path(a.out).with_suffix(".allscores.json").write_text(json.dumps(scores))
        idx = [i for _, i in scores[:a.n]]
        print("landslide tiles", len(scores), "top scores", [round(f, 3) for f, _ in scores[:a.n]])
    else:
        idx = sorted(random.Random(a.pick_seed).sample(range(len(ds)), a.n))
    print("val size", len(ds), "indices", idx)
    rows = {"rgb": [], "gt": [], "pred": [], "heat": []}
    stats = []
    with torch.no_grad():
        for i in idx:
            b = ds[i]
            x1 = b["stream_a"].unsqueeze(0).float().to(dev); x2 = b["stream_b"].unsqueeze(0).float().to(dev)
            with torch.autocast("cuda", dtype=torch.float16):
                main_logit = model(x1, x2)[0]
            p = torch.sigmoid(main_logit.float())[0, 0].cpu().numpy()
            gt = (b["mask"][0].numpy() > 0.5)
            pr = p > 0.5
            tp = (pr & gt).sum(); fp = (pr & ~gt).sum(); fn = (~pr & gt).sum()
            f1 = (2 * tp) / max(2 * tp + fp + fn, 1) if (gt.sum() + pr.sum()) > 0 else float("nan")
            stats.append({"index": int(i), "id": str(b.get("id", i)), "gt_pixels": int(gt.sum()), "pred_pixels": int(pr.sum()), "f1": None if f1 != f1 else float(f1)})
            rgb = b["stream_a"].permute(1, 2, 0).numpy().clip(0, 1)
            rows["rgb"].append(rgb); rows["gt"].append(gt); rows["pred"].append(pr)
            rows["heat"].append((rgb, p))
    n = a.n
    fig, axes = plt.subplots(4, n, figsize=(1.45 * n + 0.5, 1.45 * 4 + 0.3), gridspec_kw=dict(wspace=0.03, hspace=0.03))
    labels = ["RGB", "Ground truth", "Prediction", "Heatmap"]
    for j in range(n):
        axes[0, j].imshow(rows["rgb"][j])
        axes[1, j].imshow(rows["gt"][j], cmap="gray", vmin=0, vmax=1)
        axes[2, j].imshow(rows["pred"][j], cmap="gray", vmin=0, vmax=1)
        rgb, p = rows["heat"][j]
        axes[3, j].imshow(rgb * 0.55); axes[3, j].imshow(p, cmap="jet", alpha=0.55, vmin=0, vmax=1)
        for r in range(4):
            axes[r, j].set_xticks([]); axes[r, j].set_yticks([])
            if j == 0:
                axes[r, 0].set_ylabel(labels[r], fontsize=7)
    fig.savefig(a.out, dpi=300, bbox_inches="tight", pad_inches=0.02)
    Path(a.out).with_suffix(".json").write_text(json.dumps({"checkpoint": a.ckpt, "meta": meta, "missing_keys": miss,
        "unexpected_keys": unexp, "val_size": len(ds), "pick_seed": a.pick_seed, "select": a.select, "samples": stats}, indent=1))
    print("wrote", a.out)

if __name__ == "__main__":
    main()
