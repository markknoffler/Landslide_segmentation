import csv, json, statistics as st
from pathlib import Path
FFS = Path("/home/user/Desktop/Deep_learning_projects/4PI/Landslide_segmentation/codebase/Geo_physics_equation_derived_model/from_first_steps")
BL = json.load(open("/home/user/Desktop/Deep_learning_projects/4PI/Landslide_segmentation/codebase/project_report/gplnet_paper/assets/comparison_metrics.json"))
NAMES = {"linknet": "LinkNet", "shapeformer": "ShapeFormer", "deeplabv3plus": "DeepLabV3+", "rmau_net": "RMAUNet", "transunet": "TransUNet",
         "dual_stream_unet": "Dual Stream UNet", "dep_unet": "DEPUNet", "emr_hrnet": "EMRHRNet", "unet": "UNet", "gmnet": "GMNet",
         "dual_stream_gated": "Dual Stream Gated", "PS-GPLNet": "PS GPLNet (ours)"}
def baseline_table():
    out = []
    for ds, label in [("landslide4sense", "Landslide4Sense"), ("bijie", "Bijie")]:
        out.append((ds, sorted(BL[ds].items(), key=lambda kv: -kv[1]["val_f1"])))
    L = []
    L.append(r"\begin{tabular}{lcccccc}\toprule")
    for ds, rows in out:
        L.append(r"\multicolumn{7}{c}{\textbf{%s}}\\ \midrule" % ("Landslide4Sense" if ds.startswith("land") else "Bijie"))
        L.append(r"Model & Acc & Prec & Rec & F1 & IoU & Ep.\\ \midrule")
        for k, v in rows:
            n = NAMES[k]; ours = k == "PS-GPLNet"
            vals = [v["val_acc"], v["val_precision"], v["val_recall"], v["val_f1"], v["val_iou"]]
            cells = " & ".join((r"\textbf{%.3f}" % x) if ours else "%.3f" % x for x in vals)
            L.append((r"\textbf{%s}" % n if ours else n) + " & " + cells + " & %d" % int(v["epoch"]) + r"\\")
        L.append(r"\midrule" if ds.startswith("land") else "")
    L.append(r"\bottomrule\end{tabular}")
    return "\n".join(L)
VARS = [("full", "Full model"), ("no_fs_gate", "w/o FS gate"), ("no_mpef", "w/o MPEF routing"), ("no_cmb", "w/o CMB"), ("no_mao", "w/o MAO GeoEGCA"),
        ("no_tteb", "w/o TTEB"), ("no_prithvi", "w/o Prithvi stream"), ("path_a_only", "Path A only"), ("no_pgdi", "w/o PGDI latent cell")]
def load(ds, v):
    p = FFS / f"outputs_capacity50m/{ds}/{v}/results/epoch_metrics.csv"
    if not p.exists(): return None
    rows = {}
    for r in csv.DictReader(open(p)): rows[int(r["epoch"])] = r      # later rows (after a resume) overwrite
    ep = sorted(rows); f = [float(rows[e]["val_f1"]) for e in ep]
    b = max(range(len(f)), key=lambda i: f[i]); r = rows[ep[b]]
    tail = f[-50:]
    return dict(best_ep=ep[b], f1=f[b], iou=float(r["val_iou"]), prec=float(r["val_precision"]), rec=float(r["val_recall"]), acc=float(r["val_acc"]),
                tail_mean=st.mean(tail), tail_std=st.pstdev(tail), n=len(ep))
def ablation_table(ds, fulldata=None):
    L = [r"\begin{tabular}{lccccc}\toprule", r"Variant & F1 & IoU & Best ep. & F1 mean (last 50) & $\Delta$F1\\ \midrule"]
    full = load(ds, "full")
    for v, name in VARS:
        d = load(ds, v)
        if d is None:
            L.append(f"{name} & \\multicolumn{{5}}{{c}}{{not run at this protocol}}\\\\"); continue
        delta = "" if (v == "full" or full is None) else "%+.3f" % (d["f1"] - full["f1"])
        L.append(f"{name} & {d['f1']:.3f} & {d['iou']:.3f} & {d['best_ep']} & {d['tail_mean']:.3f}$\\pm${d['tail_std']:.3f} & {delta}\\\\")
    L.append(r"\bottomrule\end{tabular}")
    return "\n".join(L)
Path("tables/baselines.tex").write_text(baseline_table())
Path("tables/ablation_l4s.tex").write_text(ablation_table("l4s"))
Path("tables/ablation_bijie.tex").write_text(ablation_table("bijie"))
summary = {ds: {v: load(ds, v) for v, _ in VARS} for ds in ("l4s", "bijie")}
json.dump(summary, open("data/ablation_summary.json", "w"), indent=1)
for ds in summary:
    for v, d in summary[ds].items():
        if d: print(ds, v, "F1 %.3f IoU %.3f best_ep %d tail %.3f+-%.3f n=%d" % (d["f1"], d["iou"], d["best_ep"], d["tail_mean"], d["tail_std"], d["n"]))

# ---- supplement tables: full metrics and batch size per variant
def batch_of(ds, v):
    p = FFS / f"outputs_capacity50m/{ds}/{v}/results/final_metrics.csv"
    if not p.exists(): return "n/a"
    return list(csv.DictReader(open(p)))[-1]["batch_size"]
def supp_table(ds, caption_flag):
    L = [r"\begin{tabular}{lcccccccc}\toprule", r"Variant & Bs & Acc & Prec & Rec & F1 & IoU & Best ep. & Late mean\\ \midrule"]
    for v, name in VARS:
        d = load(ds, v)
        if d is None:
            L.append(f"{name} & \\multicolumn{{8}}{{c}}{{not run at this protocol}}\\\\"); continue
        L.append(f"{name} & {batch_of(ds, v)} & {d['acc']:.3f} & {d['prec']:.3f} & {d['rec']:.3f} & {d['f1']:.3f} & {d['iou']:.3f} & {d['best_ep']} & {d['tail_mean']:.3f}\\\\")
    L.append(r"\bottomrule\end{tabular}")
    return "\n".join(L)
Path("tables/supp_ablation_l4s.tex").write_text(supp_table("l4s", ""))
Path("tables/supp_ablation_bijie.tex").write_text(supp_table("bijie", ""))

# ---- main paper: one combined ablation table for both datasets (all runs)
def combined_table():
    L = [r"\begin{tabular}{l@{\hspace{6pt}}cccccc@{\hspace{10pt}}cccccc}\toprule",
         r" & \multicolumn{6}{c}{Landslide4Sense (batch 1)} & \multicolumn{6}{c}{Bijie}\\",
         r"\cmidrule(lr){2-7}\cmidrule(lr){8-13}",
         r"Variant & F1 & IoU & Prec & Rec & Late mean & $\Delta$F1 & Bs & F1 & IoU & Prec & Rec & Late mean\\ \midrule"]
    fl = load("l4s", "full")
    for v, name in VARS:
        d = load("l4s", v); b = load("bijie", v)
        delta = "" if v == "full" else "%+.3f" % (d["f1"] - fl["f1"])
        delta = delta.replace("-0.000", "+0.000").replace("-", "$-$")
        left = f"{d['f1']:.3f} & {d['iou']:.3f} & {d['prec']:.3f} & {d['rec']:.3f} & {d['tail_mean']:.3f}$\\pm${d['tail_std']:.3f} & {delta}"
        if b is None:
            right = r"\multicolumn{6}{c}{not run}"
        else:
            right = f"{batch_of('bijie', v)} & {b['f1']:.3f} & {b['iou']:.3f} & {b['prec']:.3f} & {b['rec']:.3f} & {b['tail_mean']:.3f}$\\pm${b['tail_std']:.3f}"
        L.append(f"{name} & " + left + " & " + right + r"\\")
    L.append(r"\bottomrule\end{tabular}")
    return "\n".join(L)
Path("tables/ablation_combined.tex").write_text(combined_table())
# supplement: accuracy and precision and recall for Bijie plus accuracy for L4S
def extra_table():
    L = [r"\begin{tabular}{lcccccccc}\toprule",
         r" & \multicolumn{4}{c}{Landslide4Sense} & \multicolumn{4}{c}{Bijie}\\ \cmidrule(lr){2-5}\cmidrule(lr){6-9}",
         r"Variant & Acc & Best ep. & F1 & IoU & Acc & Best ep. & Prec & Rec\\ \midrule"]
    for v, name in VARS:
        d = load("l4s", v); b = load("bijie", v)
        l = f"{d['acc']:.3f} & {d['best_ep']} & {d['f1']:.3f} & {d['iou']:.3f}"
        r = r"\multicolumn{4}{c}{not run}" if b is None else f"{b['acc']:.3f} & {b['best_ep']} & {b['prec']:.3f} & {b['rec']:.3f}"
        L.append(f"{name} & {l} & {r}\\\\")
    L.append(r"\bottomrule\end{tabular}")
    return "\n".join(L)
Path("tables/supp_ablation_extra.tex").write_text(extra_table())
