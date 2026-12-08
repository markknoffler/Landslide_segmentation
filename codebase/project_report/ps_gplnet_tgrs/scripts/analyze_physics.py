"""Empirical check of the analysis section on retained checkpoints: MPEF routing weights, learned materials and proxy maps. GPU 1 only."""
import sys, json, torch, numpy as np
sys.path.insert(0, "scripts")
from make_qualitative import *
from torch.utils.data import DataLoader, Subset
from physics.params import positive_scale
ckpt, fc, ds_name, root, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
compact = len(sys.argv) > 6 and sys.argv[6] == "compact"
dev = torch.device("cuda:0")
model, meta, _, _ = build_model(ckpt, 32, dev, "tf_efficientnet_b0", 4, 512, 1024) if compact else build_model(ckpt, fc, dev)
mp = model.physics_decoder.fuse_main
store = {"wA": [], "feA": [], "feB": []}
def pre(mod, args):
    la, lb, aa, ha, ma, ab, hb, mb = args
    feA = mod._failure_energy(aa, ha, ma, la); feB = mod._failure_energy(ab, hb, mb, lb)
    w = torch.softmax(torch.cat([feA, feB], 1), 1)[:, 0]
    store["wA"].append(w.flatten().float().cpu()); store["feA"].append(feA.flatten().float().cpu()); store["feB"].append(feB.flatten().float().cpu())
mp.register_forward_pre_hook(pre)
ds = val_dataset(ds_name, root)
idx = list(range(0, len(ds), max(1, len(ds) // 120)))[:120]
dl = DataLoader(Subset(ds, idx), batch_size=2, shuffle=False, num_workers=2)
with torch.no_grad():
    for b in dl:
        x1 = b["stream_a"].float().to(dev); x2 = b["stream_b"].float().to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            model(x1, x2)
wA = torch.cat(store["wA"]).numpy(); feA = torch.cat(store["feA"]).numpy(); feB = torch.cat(store["feB"]).numpy()
def q(a): return {k: float(v) for k, v in zip(["min", "p1", "p50", "p99", "max", "mean", "std"], [a.min(), *np.percentile(a, [1, 50, 99]), a.max(), a.mean(), a.std()])}
res = {"n_images": len(idx), "n_pixels": int(wA.size), "wA": q(wA), "FE_A": q(feA), "FE_B": q(feB), "abs_FE_diff_mean": float(np.abs(feA - feB).mean()),
       "frac_pixels_within_0.45_0.55": float(((wA > 0.45) & (wA < 0.55)).mean()),
       "theory_interval": [float(1 / (1 + np.e)), float(1 / (1 + np.exp(-1.0)))],
       "mpef_materials": {k: float(positive_scale(getattr(mp, k)).item()) for k in ["w_c", "w_phi", "w_gamma", "w_m"]}}
def mapper(m): return {k: float(getattr(m, k).item()) for k in ["w_alpha", "b_alpha", "w_h", "b_h", "w_m", "b_m"]}
res["proxy_rgb"] = mapper(model.proxy_rgb); res["proxy_dem"] = mapper(model.proxy_dem)
for nm, enc in [("enc_phys_rgb", model.enc_phys_rgb), ("enc_phys_dem", model.enc_phys_dem)]:
    pc = enc.pixel
    res[nm] = {"psi_mean": float(pc.psi.mean()), "psi_min": float(pc.psi.min()), "psi_max": float(pc.psi.max())}
    for k in ["w_c", "w_phi", "w_gamma", "w_m"]:
        v = positive_scale(getattr(pc, k)); res[nm][k + "_pos_mean"] = float(v.mean()); res[nm][k + "_pos_min"] = float(v.min()); res[nm][k + "_pos_max"] = float(v.max())
Path(out).write_text(json.dumps(res, indent=1))
np.save(out.replace(".json", "_wA_sample.npy"), np.random.RandomState(0).choice(wA, size=200000, replace=False))
print(json.dumps({k: res[k] for k in ["wA", "FE_A", "FE_B", "abs_FE_diff_mean", "frac_pixels_within_0.45_0.55", "mpef_materials", "proxy_rgb", "proxy_dem"]}, indent=1))
