#!/usr/bin/env python3
"""Numerical companion to the derivation of the neural factor of safety (Section III and S1).

Checks (i) the exact fixed point identity FS = B / (D + C/FS), (ii) the first order expansion, and
(iii) how well the surrogate with one fitted water coefficient w_m tracks the classical formula over a
grid of typical soil and slope values. Writes data/derivation_check.json. CPU only.
"""
import json, numpy as np
rng = np.random.default_rng(0)
gam_w = 9.81
# physical grid (kN/m^3, kPa, m, degrees): typical colluvial soils on 10 to 40 degree slopes
cgrid = [2.0, 5.0, 10.0]; phigrid = [25.0, 30.0, 35.0]; gam = 19.0
zgrid = [1.0, 2.0, 4.0]; agrid = np.deg2rad(np.arange(12, 41, 4.0)); mgrid = np.linspace(0, 1, 6)
rows = []
for c in cgrid:
    for ph in phigrid:
        for z in zgrid:
            for a in agrid:
                for m in mgrid:
                    A = gam * z * np.sin(a) * np.cos(a)                 # driving shear stress D
                    B = c + gam * z * np.cos(a) ** 2 * np.tan(np.deg2rad(ph))
                    C = m * gam_w * z * np.cos(a) ** 2 * np.tan(np.deg2rad(ph))
                    if C >= B: continue
                    fs = (B - C) / A
                    rows.append((c, ph, z, a, m, A, B, C, fs))
R = np.array(rows); c, ph, z, a, m, A, B, C, fs = R.T
# (i) exact identity
ident = B / (A + C / fs)
err_ident = float(np.max(np.abs(ident - fs) / fs))
# (ii) first order expansion S = (A/B)(1 + C/B)
fs1 = 1.0 / ((A / B) * (1 + C / B))
rel1 = np.abs(fs1 - fs) / fs
# (iii) surrogate with materials set to c, gamma*tan(phi), gamma and one fitted w_m (per slab, h=z)
N = c + gam * np.tan(np.deg2rad(ph)) * z * np.cos(a) ** 2
Dd = gam * z * np.sin(a) * np.cos(a)
# fs = N / (Dd + w m)  ->  w = (N/fs - Dd) / m   for m>0 ; least squares for common w over all rows
mask = m > 0
w_target = (N[mask] / fs[mask] - Dd[mask]) / m[mask]          # = C/(fs m) the implicit coefficient
w_ls = float(np.sum(w_target * m[mask] ** 2 / 1.0) / np.sum(m[mask] ** 2))
w_med = float(np.median(w_target))
def surr(w): return N / (Dd + w * m)
out = {"n_points": int(len(fs)), "identity_max_rel_error": err_ident,
       "first_order_rel_error_median": float(np.median(rel1)), "first_order_rel_error_p95": float(np.percentile(rel1, 95)),
       "implicit_water_coefficient_quantiles": {q: float(np.percentile(w_target, q)) for q in (5, 25, 50, 75, 95)},
       "w_fit_median": w_med}
for name, w in (("median", w_med),):
    s = surr(w); rel = np.abs(s - fs) / fs
    out["surrogate_" + name] = {"w": w, "rel_err_median": float(np.median(rel)), "rel_err_p95": float(np.percentile(rel, 95)),
                                "rank_corr": float(np.corrcoef(np.argsort(np.argsort(s)), np.argsort(np.argsort(fs)))[0, 1]),
                                "fs_lt1_agreement": float(np.mean((s < 1) == (fs < 1)))}
# dry cohesionless check
a0 = agrid; fs_dry = np.tan(np.deg2rad(30.0)) / np.tan(a0); s_dry = (gam * np.tan(np.deg2rad(30))) / gam / np.tan(a0)
out["dry_limit_max_abs_diff"] = float(np.max(np.abs(fs_dry - s_dry)))
# worked example for the supplement
ex = dict(c=5.0, phi=30.0, gam=19.0, z=2.0, alpha=30.0, m=0.5)
aa = np.deg2rad(ex["alpha"]); Ae = ex["gam"] * ex["z"] * np.sin(aa) * np.cos(aa)
Be = ex["c"] + ex["gam"] * ex["z"] * np.cos(aa) ** 2 * np.tan(np.deg2rad(ex["phi"]))
Ce = ex["m"] * gam_w * ex["z"] * np.cos(aa) ** 2 * np.tan(np.deg2rad(ex["phi"]))
fse = (Be - Ce) / Ae
out["example"] = dict(ex, A=float(Ae), B=float(Be), C=float(Ce), FS_classical=float(fse), FS_dry=float(Be / Ae),
                      FS_first_order=float(1 / ((Ae / Be) * (1 + Ce / Be))), implicit_w=float(Ce / fse / ex["m"]),
                      FS_surrogate_median_w=float(Be / (Ae + w_med * ex["m"])))
json.dump(out, open("data/derivation_check.json", "w"), indent=1)
print(json.dumps(out, indent=1))
