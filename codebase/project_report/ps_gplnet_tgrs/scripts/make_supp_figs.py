#!/usr/bin/env python3
"""Supplement figures: (1) classical versus surrogate factor of safety on a physical grid,
(2) validation F1 per epoch of every ablation variant on both datasets."""
import csv, json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
FFS = "/home/user/Desktop/Deep_learning_projects/4PI/Landslide_segmentation/codebase/Geo_physics_equation_derived_model/from_first_steps"
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
# ---------- figure 1 : derivation check
gam_w = 9.81; gam = 19.0
rows = []
for c in (2.0, 5.0, 10.0):
    for ph in (25.0, 30.0, 35.0):
        for z in (1.0, 2.0, 4.0):
            for a in np.deg2rad(np.arange(12, 41, 4.0)):
                for m in np.linspace(0, 1, 6):
                    A = gam * z * np.sin(a) * np.cos(a); B = c + gam * z * np.cos(a) ** 2 * np.tan(np.deg2rad(ph))
                    C = m * gam_w * z * np.cos(a) ** 2 * np.tan(np.deg2rad(ph))
                    if C < B: rows.append((A, B, C, m, (B - C) / A))
A, B, C, m, fs = np.array(rows).T
fs1 = (B / A) / (1 + C / B)
w = np.median(((B / fs - A)[m > 0]) / m[m > 0]); fsn = B / (A + w * m)
kappa = (C / fs)[m > 0] / m[m > 0]
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw=dict(wspace=0.42))
lim = (0.3, 5.0)
for a_, y, t, col in ((ax[0], fs1, "first order closure (kappa fixed per point)", "#1f77b4"), (ax[1], fsn, "surrogate with one shared $w_m$", "#d62728")):
    a_.scatter(fs, y, s=3, alpha=0.35, color=col, linewidths=0)
    a_.plot(lim, lim, color="k", lw=0.6); a_.axvline(1, color="#888", lw=0.5, ls="--"); a_.axhline(1, color="#888", lw=0.5, ls="--")
    a_.set_xlim(lim); a_.set_ylim(lim); a_.set_xscale("log"); a_.set_yscale("log")
    a_.set_xlabel("classical $\\mathrm{FS}_{cl}$"); a_.set_ylabel("approximation")
ax[0].set_title("(a) first order coefficient $\\kappa_w$", fontsize=8); ax[1].set_title("(b) one shared $w_m=%.1f$" % w, fontsize=8)
ax[2].hist(kappa, bins=30, color="#6a4fb3", alpha=0.85); ax[2].axvline(w, color="k", lw=0.8, ls="--")
ax[2].set_xlabel("water coefficient $\\omega$ (kPa)"); ax[2].set_ylabel("count"); ax[2].set_title("(c) spread of $\\omega$", fontsize=8)
fig.savefig("figures/supp_derivation_check.pdf", bbox_inches="tight", pad_inches=0.02)
# ---------- figure 2 : training curves
VARS = [("full", "Full", "#000000"), ("no_fs_gate", "w/o FS gate", "#2ca02c"), ("no_mpef", "w/o MPEF", "#1f77b4"), ("no_cmb", "w/o CMB", "#9467bd"),
        ("no_mao", "w/o MAO", "#8c564b"), ("no_tteb", "w/o TTEB", "#e377c2"), ("no_prithvi", "w/o Prithvi", "#d62728"), ("path_a_only", "Path A only", "#ff7f0e"), ("no_pgdi", "w/o PGDI latent", "#17becf")]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.18))
for a_, ds, ttl in ((ax[0], "l4s", "(a) Landslide4Sense"), (ax[1], "bijie", "(b) Bijie")):
    for v, lab, col in VARS:
        try: rd = csv.DictReader(open(f"{FFS}/outputs_capacity50m/{ds}/{v}/results/epoch_metrics.csv"))
        except FileNotFoundError: continue
        r = {int(x["epoch"]): float(x["val_f1"]) for x in rd}
        ep = sorted(r); y = np.array([r[e] for e in ep]); k = 3
        ys = np.convolve(np.pad(y, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")
        a_.plot(ep, ys, lw=1.4 if v == "full" else 0.9, color=col, label=lab)
    a_.set_xlabel("epoch"); a_.set_title(ttl, fontsize=8.5); a_.grid(alpha=0.25, lw=0.4); a_.set_ylim(0, 1)
ax[0].set_ylabel("validation F1 (3 epoch moving mean)"); fig.legend(*ax[0].get_legend_handles_labels(), fontsize=6.5, ncol=9, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.08), columnspacing=1.0, handlelength=1.5)
fig.savefig("figures/supp_training_curves.pdf", bbox_inches="tight", pad_inches=0.02)
print("ok", len(fs), w)
