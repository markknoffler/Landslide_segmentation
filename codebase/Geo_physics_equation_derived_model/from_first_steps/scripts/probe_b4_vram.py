#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from losses import DualStreamLoss
from model import GeoPhysicsLandslideNet

PRITHVI = (
    "/home/user/Desktop/Deep_learning_projects/4PI/prithvi_weights/"
    "models--ibm-nasa-geospatial--Prithvi-EO-2.0-100M-TL"
)


def _set_checkpoint(model: GeoPhysicsLandslideNet, enabled: bool) -> None:
    model.activation_checkpoint = enabled
    if model.encoder_fm is not None:
        model.encoder_fm.activation_checkpoint = enabled
    for skip in model.skips:
        skip.activation_checkpoint = enabled


def _try_step(model, crit, device, use_amp: bool) -> str:
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=3e-4)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    try:
        x1 = torch.randn(1, 3, 256, 256, device=device)
        x2 = torch.randn(1, 3, 256, 256, device=device)
        y = torch.randint(0, 2, (1, 1, 256, 256), device=device).float()
        with torch.autocast(device_type="cuda", enabled=use_amp):
            main, a2, a3, reg = model(x1, x2)
            loss = crit(main, a2, a3, reg, y)["loss"]
        loss.backward()
        opt.step()
        alloc = torch.cuda.max_memory_allocated() / 1e9
        reserved = torch.cuda.max_memory_reserved() / 1e9
        return f"peak_alloc={alloc:.2f} peak_reserved={reserved:.2f} OK"
    except Exception as exc:
        return f"FAIL {type(exc).__name__}: {exc}"
    finally:
        model.zero_grad(set_to_none=True)
        del opt
        torch.cuda.empty_cache()


def main() -> None:
    import os
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info(0)
    fusion = 448
    if "--fusion" in sys.argv:
        fusion = int(sys.argv[sys.argv.index("--fusion") + 1])
    print(f"CUDA_VISIBLE_DEVICES={visible} free={free/1e9:.2f}/{total/1e9:.2f} fusion={fusion}")
    model = GeoPhysicsLandslideNet(
        backbone="tf_efficientnet_b4",
        pretrained=True,
        freeze_backbone=True,
        prithvi_snapshot=PRITHVI,
        lora_rank=8,
        fusion_channels=fusion,
        activation_checkpoint=False,
    ).to(device)
    model.train()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_n = sum(p.numel() for p in model.parameters())
    eff_train = sum(p.numel() for p in list(model.encoder_rgb.parameters()) + list(model.encoder_dem.parameters()) if p.requires_grad)
    print(
        f"trainable={trainable/1e6:.2f}M total={total_n/1e6:.2f}M "
        f"effnet_trainable={eff_train} weights_gb={torch.cuda.memory_allocated()/1e9:.2f}"
    )
    crit = DualStreamLoss()
    modes = [(False, False), (True, False), (False, True), (True, True)]
    if "--ckpt" in sys.argv or "--amp" in sys.argv:
        modes = [("--ckpt" in sys.argv, "--amp" in sys.argv)]
    for ckpt, use_amp in modes:
        _set_checkpoint(model, ckpt)
        result = _try_step(model, crit, device, use_amp)
        print(f"ckpt={ckpt} amp={use_amp} {result}", flush=True)


if __name__ == "__main__":
    main()
