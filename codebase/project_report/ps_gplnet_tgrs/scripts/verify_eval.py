"""Re-evaluate a checkpoint on its validation split under several metric definitions. GPU 1 only."""
import sys, json, torch, numpy as np
sys.path.insert(0, "scripts")
from make_qualitative import *
from metrics import get_statistics, f1, iou, precision, recall, acc
from torch.utils.data import DataLoader
ckpt, fc, ds_name, root, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
compact = len(sys.argv) > 6 and sys.argv[6] == "compact"
dev = torch.device("cuda:0")
model, meta, _, _ = build_model(ckpt, 32, dev, "tf_efficientnet_b0", 4, 512, 1024) if compact else build_model(ckpt, fc, dev)
dl = DataLoader(val_dataset(ds_name, root), batch_size=4, shuffle=False, num_workers=2)
TP = []; FP = []; FN = []; TN = []
with torch.no_grad():
    for b in dl:
        x1 = b["stream_a"].float().to(dev); x2 = b["stream_b"].float().to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(x1, x2)[0]
        tp, fp, fn, tn = get_statistics(torch.sigmoid(lg.float()).cpu(), b["mask"], 0.5)
        TP.append(tp); FP.append(fp); FN.append(fn); TN.append(tn)
tp, fp, fn, tn = [torch.cat(v) for v in (TP, FP, FN, TN)]
pos = (tp + fn) > 0
res = {"n_images": int(len(tp)), "n_images_with_landslide": int(pos.sum()), "checkpoint": ckpt, "meta": meta}
res["protocol_imagewise_mean"] = {"acc": float(acc(tp, fp, fn, tn)), "precision": float(precision(tp, fp, fn, tn)), "recall": float(recall(tp, fp, fn, tn)), "f1": float(f1(tp, fp, fn, tn)), "iou": float(iou(tp, fp, fn, tn))}
T, F, N = tp.sum().item(), fp.sum().item(), fn.sum().item()
res["pooled_pixels"] = {"precision": T / max(T + F, 1), "recall": T / max(T + N, 1), "f1": 2 * T / max(2 * T + F + N, 1), "iou": T / max(T + F + N, 1)}
res["landslide_images_only_imagewise_mean"] = {"f1": float(f1(tp[pos], fp[pos], fn[pos], tn[pos])), "iou": float(iou(tp[pos], fp[pos], fn[pos], tn[pos]))}
neg = ~pos
res["background_images"] = {"n": int(neg.sum()), "fraction_with_zero_predicted_pixels": float(((tp + fp)[neg] == 0).float().mean()) if neg.any() else None}
det = ((tp + fp) >= 20)  # predicted area of at least 20 pixels counts as an image level detection
res["image_level_detection_min20px"] = {"sensitivity": float(det[pos].float().mean()), "specificity": float((~det[neg]).float().mean()) if neg.any() else None}
Path(out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
