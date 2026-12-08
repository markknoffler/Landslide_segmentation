import json, csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
FFS = "/home/user/Desktop/Deep_learning_projects/4PI/Landslide_segmentation/codebase/Geo_physics_equation_derived_model/from_first_steps"
sp = lambda x: np.log1p(np.exp(x)); sig = lambda x: 1 / (1 + np.exp(-x))
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.5), gridspec_kw=dict(wspace=0.28, width_ratios=[1, 1.25]))
# (a) failure region for unit materials: FS<1 iff h*cos(a)(sin a - cos a) > 1-m ; max over a gives (sqrt2-1)/2
m = np.linspace(0, 1, 200); kmax = (np.sqrt(2) - 1) / 2
a = ax[0]; a.fill_between(m, (1 - m) / kmax, 6, color="#f4b6b6", label="FS < 1 reachable (some $\\alpha$)")
a.plot(m, (1 - m) / kmax, color="#a11", lw=0.9)
cols = {"bijie": "#1f77b4", "l4s_compact": "#2ca02c", "l4s_50m": "#ff7f0e"}; names = {"bijie": "Bijie B4", "l4s_compact": "L4S compact", "l4s_50m": "L4S 46M"}
for k in cols:
    d = json.load(open(f"data/physics_{k}.json"))
    for path, mk in [("proxy_rgb", "o"), ("proxy_dem", "s")]:
        p = d[path]; hmax = max(sp(p["w_h"] + p["b_h"]), sp(p["b_h"])) + 1e-4; mmax = max(sig(p["w_m"] + p["b_m"]), sig(p["b_m"]))
        a.scatter([mmax], [hmax], marker=mk, s=18, color=cols[k], zorder=3, label=f"{names[k]} {'optical' if path == 'proxy_rgb' else 'DEM'} path" if False else None)
a.scatter([], [], marker="o", color="gray", s=14, label="optical path proxy range"); a.scatter([], [], marker="s", color="gray", s=14, label="DEM path proxy range")
for k in cols: a.scatter([], [], marker="o", color=cols[k], s=14, label=names[k])
a.set_xlim(0, 1); a.set_ylim(0, 6); a.set_xlabel("maximum reachable moisture proxy $m$"); a.set_ylabel("maximum reachable depth proxy $h$")
a.set_title("(a) FS$<$1 needs $h>4.83\\,(1-m)$ at unit materials", fontsize=7.5); a.legend(fontsize=5.6, loc="upper right", frameon=False)
# (b) validation F1 curves of the controlled ablation on L4S
b = ax[1]
sel = [("full", "Full", "#000000"), ("no_prithvi", "w/o Prithvi", "#d62728"), ("no_cmb", "w/o CMB", "#9467bd"), ("no_mao", "w/o MAO", "#8c564b"), ("no_fs_gate", "w/o FS gate", "#2ca02c"), ("no_mpef", "w/o MPEF", "#1f77b4")]
for v, lab, c in sel:
    rows = {}
    for r in csv.DictReader(open(f"{FFS}/outputs_capacity50m/l4s/{v}/results/epoch_metrics.csv")): rows[int(r["epoch"])] = float(r["val_f1"])
    ep = sorted(rows); y = np.array([rows[e] for e in ep]); k = 5
    ys = np.convolve(np.pad(y, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    b.plot(ep, ys, lw=1.0 if v != "full" else 1.5, color=c, label=lab)
b.set_xlabel("epoch"); b.set_ylabel("validation F1 (5 epoch moving mean)"); b.set_title("(b) L4S controlled ablation: early peak, then decay", fontsize=7.5)
b.legend(fontsize=5.8, ncol=2, frameon=False, loc="lower left"); b.set_ylim(0.2, 0.62); b.grid(alpha=0.25, lw=0.4)
fig.savefig("figures/fig_analysis.pdf", bbox_inches="tight", pad_inches=0.02); print("ok")
