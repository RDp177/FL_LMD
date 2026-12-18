"""Qualitative figures (image, ground truth, predictions) on TEST splits.

Usage: python predict_graphs.py --tag TAG
"""

import os, re, argparse

import numpy as np
from PIL import Image
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import config
from data_utils import build_client_datasets, build_heldout_datasets
from model      import build_model


GRAPH_DIR = os.path.join(config.OUTPUT_DIR, "graphs_predictions")

PRED_COLOR = [1.0, 0.0, 0.0, 0.45]      # prediction overlay — red
GT_COLOR   = [0.0, 1.0, 0.0, 0.45]      # ground truth overlay — green
TP, FP, FN = [0.15, 0.75, 0.25], [0.85, 0.15, 0.15], [0.20, 0.35, 0.95]


def _label(name):
    return name.replace("（", "(").replace("）", ")")


def _slug(name):
    """Filename-safe subdataset name (must match evaluate_domain_adaptation.py)."""
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def _save(fig, filename):
    os.makedirs(GRAPH_DIR, exist_ok=True)
    path = os.path.join(GRAPH_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [pred-graph] Saved: {path}")


def _pick_patch(ds, pct=75):
    """Index of the test patch at the given landslide-fraction percentile."""
    fracs = []
    for f in ds.files:
        mp = os.path.join(ds.mask_dir, f)
        if not os.path.exists(mp):
            alt = f[:-4] + (".TIF" if f.lower().endswith(".tif") else ".tif")
            mp = os.path.join(ds.mask_dir, alt)
        # > 0, matching LandslideDataset (masks may be 0/1 or 0/255).
        m = np.array(Image.open(mp).convert("L")) > 0
        fracs.append(m.mean())
    fracs = np.array(fracs)
    nz = np.nonzero(fracs)[0]
    if len(nz) == 0:
        return int(np.argmax(fracs)), 0.0
    target = np.percentile(fracs[nz], pct)
    idx = nz[np.argmin(np.abs(fracs[nz] - target))]
    return int(idx), float(fracs[idx])


@torch.no_grad()
def _predict(model, ds, idx, device):
    """Returns (raw RGB uint8, gt bool, pred bool) for one patch."""
    img_t, mask_t = ds[idx]
    model.eval()
    logits = model(img_t.unsqueeze(0).to(device))
    pred = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(bool)
    raw = np.asarray(Image.open(os.path.join(ds.img_dir, ds.files[idx])).convert("RGB"))
    gt = mask_t.numpy().astype(bool) if mask_t.ndim == 2 else mask_t.numpy()[0].astype(bool)
    return raw, gt, pred


def _iou(gt, pred):
    inter = np.logical_and(gt, pred).sum()
    union = np.logical_or(gt, pred).sum()
    return 100.0 * inter / union if union else 0.0


def _show_image(ax, raw, title, fs=8):
    ax.imshow(raw); ax.set_title(title, fontsize=fs); ax.axis("off")


def _show_mask(ax, raw, mask, color, title, fs=8):
    ax.imshow(raw)
    ov = np.zeros((*mask.shape, 4)); ov[mask] = color
    ax.imshow(ov)
    ax.set_title(title, fontsize=fs); ax.axis("off")


def _show_error(ax, raw, gt, pred, title, fs=8):
    """TP/FP/FN error map (green/red/blue)."""
    ax.imshow(raw, alpha=0.55)
    ov = np.zeros((*gt.shape, 4))
    ov[np.logical_and(gt, pred)]  = [*TP, 0.75]
    ov[np.logical_and(~gt, pred)] = [*FP, 0.75]
    ov[np.logical_and(gt, ~pred)] = [*FN, 0.75]
    ax.imshow(ov)
    ax.set_title(title, fontsize=fs); ax.axis("off")


def _error_legend(fig):
    fig.legend(handles=[Patch(color=TP, label="TP — correct"),
                        Patch(color=FP, label="FP — false alarm"),
                        Patch(color=FN, label="FN — missed")],
               loc="lower center", ncol=3, fontsize=9)


def _student(path, device):
    if not os.path.exists(path):
        return None
    m = build_model(config.GLOBAL_STUDENT_ARCHITECTURE,
                    config.GLOBAL_STUDENT_ENCODER).to(device)
    m.load_state_dict(torch.load(path, map_location=device))
    return m


def _client_model(info, ckpt_dir, device):
    p = os.path.join(ckpt_dir, f"client_{info['cid']}.pt")
    if not os.path.exists(p):
        return None
    m = build_model(info["architecture"], info["encoder"]).to(device)
    m.load_state_dict(torch.load(p, map_location=device))
    return m


def p1_clients(tag, cds, student, device):
    """Each client's test patch: image, ground truth, own model and student."""
    ckpt_dir = os.path.join(config.CHECKPOINT_DIR, f"{tag}_personal_best_clients")
    if not os.path.isdir(ckpt_dir):
        ckpt_dir = os.path.join(config.CHECKPOINT_DIR, f"{tag}_best_clients")
    if not os.path.isdir(ckpt_dir):
        print("  [pred-graph] Skipping P1 — no client checkpoints"); return

    fig, axes = plt.subplots(len(cds), 4, figsize=(13, 3.2 * len(cds)))
    for row, info in enumerate(cds):
        ds = info["test_ds"]
        idx, frac = _pick_patch(ds)
        raw, gt, stu_pred = _predict(student, ds, idx, device)
        own = _client_model(info, ckpt_dir, device)
        own_pred = _predict(own, ds, idx, device)[2] if own is not None else None
        del own

        _show_image(axes[row, 0], raw,
                    f"CID {info['cid']} · {_label(info['subdataset'])}\n"
                    f"{info['domain'].upper()} · {frac*100:.1f}% landslide")
        _show_mask(axes[row, 1], raw, gt, GT_COLOR, "ground truth")
        if own_pred is not None:
            _show_mask(axes[row, 2], raw, own_pred, PRED_COLOR,
                       f"own model — IoU {_iou(gt, own_pred):.1f}%")
        else:
            axes[row, 2].axis("off")
        _show_mask(axes[row, 3], raw, stu_pred, PRED_COLOR,
                   f"global student — IoU {_iou(gt, stu_pred):.1f}%")
    fig.suptitle(f"{tag} — P1: client test predictions, own model vs global student", y=1.0)
    fig.tight_layout()
    _save(fig, "P1_clients_test_predictions.png")


def p2_heldout_zt_vs_ft(tag, hds, student, device):
    """Held-out regions: image, ground truth, zero-shot and adapted predictions."""
    adapted_dir = os.path.join(config.CHECKPOINT_DIR, f"{tag}_adapted")
    fig, axes = plt.subplots(len(hds), 4, figsize=(13, 3.2 * len(hds)))
    for row, h in enumerate(hds):
        ds = h["test_dataset"]
        idx, frac = _pick_patch(ds)
        raw, gt, zt = _predict(student, ds, idx, device)

        _show_image(axes[row, 0], raw,
                    f"{_label(h['name'])}\n{h['domain'].upper()} · {frac*100:.1f}% landslide")
        _show_mask(axes[row, 1], raw, gt, GT_COLOR, "ground truth")
        _show_mask(axes[row, 2], raw, zt, PRED_COLOR, f"ZT (zero-shot) — IoU {_iou(gt, zt):.1f}%")

        ft_path = os.path.join(adapted_dir, f"student_{_slug(h['name'])}.pt")
        ft_model = _student(ft_path, device)
        if ft_model is None:
            axes[row, 3].axis("off")
            axes[row, 3].set_title("FT — run evaluate_domain_adaptation.py", fontsize=8)
        else:
            _, _, ft = _predict(ft_model, ds, idx, device)
            _show_mask(axes[row, 3], raw, ft, PRED_COLOR, f"FT (adapted) — IoU {_iou(gt, ft):.1f}%")
            del ft_model
    fig.suptitle(f"{tag} — P2: unseen regions, zero-shot vs fine-tuned", y=1.0)
    fig.tight_layout()
    _save(fig, "P2_heldout_zt_vs_ft.png")


def p3_error_map(tag, hds, student, device):
    adapted_dir = os.path.join(config.CHECKPOINT_DIR, f"{tag}_adapted")
    fig, axes = plt.subplots(len(hds), 3, figsize=(10.5, 3.3 * len(hds)))
    for row, h in enumerate(hds):
        ds = h["test_dataset"]
        idx, frac = _pick_patch(ds)
        raw, gt, zt = _predict(student, ds, idx, device)
        _show_image(axes[row, 0], raw, f"{_label(h['name'])}\n{frac*100:.1f}% landslide")
        _show_error(axes[row, 1], raw, gt, zt, f"ZT — IoU {_iou(gt, zt):.1f}%")
        ft_model = _student(os.path.join(adapted_dir, f"student_{_slug(h['name'])}.pt"), device)
        if ft_model is None:
            axes[row, 2].axis("off"); axes[row, 2].set_title("FT unavailable", fontsize=8)
        else:
            _, _, ft = _predict(ft_model, ds, idx, device)
            _show_error(axes[row, 2], raw, gt, ft, f"FT — IoU {_iou(gt, ft):.1f}%")
            del ft_model
    fig.suptitle(f"{tag} — P3: error maps on unseen regions", y=1.0)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    _error_legend(fig)
    _save(fig, "P3_error_map_heldout.png")


def p4_sensor_failure(tag, cds, hds, student, device):
    """Same location, two sensors: Longxi River UAV vs SAT (plus palu)."""
    want = ["Longxi River（UAV）", "Longxi River(SAT)", "palu"]
    rows = []
    for info in cds:
        if info["subdataset"] in want:
            rows.append((info["subdataset"], info["domain"], info["test_ds"], "training client"))
    for h in hds:
        if h["name"] == "Lombok":
            rows.append((h["name"], h["domain"], h["test_dataset"], "held-out"))
    if not rows:
        print("  [pred-graph] Skipping P4 — expected subdatasets not found"); return

    fig, axes = plt.subplots(len(rows), 3, figsize=(10.5, 3.3 * len(rows)))
    for row, (name, dom, ds, role) in enumerate(rows):
        idx, frac = _pick_patch(ds)
        raw, gt, pred = _predict(student, ds, idx, device)
        _show_image(axes[row, 0], raw,
                    f"{_label(name)}\n{dom.upper()} · {role} · {frac*100:.1f}% landslide")
        _show_mask(axes[row, 1], raw, gt, GT_COLOR, "ground truth")
        _show_error(axes[row, 2], raw, gt, pred, f"student — IoU {_iou(gt, pred):.1f}%")
    fig.suptitle(f"{tag} — P4: the same river, two sensors (plus the two other collapses)", y=1.0)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    _error_legend(fig)
    _save(fig, "P4_sensor_failure_comparison.png")


def p5_degradation(tag, hds, student, device):
    final = _student(os.path.join(config.CHECKPOINT_DIR, f"{tag}_final.pt"), device)
    if final is None:
        print("  [pred-graph] Skipping P5 — no _final.pt"); return
    fig, axes = plt.subplots(len(hds), 3, figsize=(10.5, 3.3 * len(hds)))
    for row, h in enumerate(hds):
        ds = h["test_dataset"]
        idx, frac = _pick_patch(ds)
        raw, gt, p_best = _predict(student, ds, idx, device)
        _, _, p_final   = _predict(final, ds, idx, device)
        _show_mask(axes[row, 0], raw, gt, GT_COLOR,
                   f"{_label(h['name'])}\nground truth · {frac*100:.1f}%")
        _show_mask(axes[row, 1], raw, p_best,  PRED_COLOR, f"best round — IoU {_iou(gt, p_best):.1f}%")
        _show_mask(axes[row, 2], raw, p_final, PRED_COLOR, f"round 100 — IoU {_iou(gt, p_final):.1f}%")
    del final
    fig.suptitle(f"{tag} — P5: student degradation, best round vs final round", y=1.0)
    fig.tight_layout()
    _save(fig, "P5_student_degradation_visual.png")


def p6_best_worst(tag, cds, student, device):
    """The student's strongest and weakest client domains."""
    by_name = {c["subdataset"]: c for c in cds}
    picks = [n for n in ("Jiuzhai valley (UAV-0.5m)", "palu") if n in by_name]
    if len(picks) < 2:
        print("  [pred-graph] Skipping P6 — expected subdatasets not found"); return
    fig, axes = plt.subplots(len(picks), 3, figsize=(10.5, 3.3 * len(picks)))
    for row, name in enumerate(picks):
        info = by_name[name]; ds = info["test_ds"]
        idx, frac = _pick_patch(ds)
        raw, gt, pred = _predict(student, ds, idx, device)
        _show_image(axes[row, 0], raw,
                    f"CID {info['cid']} · {_label(name)}\n{info['domain'].upper()} · {frac*100:.1f}%")
        _show_mask(axes[row, 1], raw, gt, GT_COLOR, "ground truth")
        _show_error(axes[row, 2], raw, gt, pred, f"student — IoU {_iou(gt, pred):.1f}%")
    fig.suptitle(f"{tag} — P6: the student's best and worst domains", y=1.0)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    _error_legend(fig)
    _save(fig, "P6_best_worst_student.png")


def p7_student_server_test(tag, cds, student, device):
    """Student predictions on each client's server-test split."""
    rows = [c for c in cds if c.get("global_ds") is not None]
    if not rows:
        print("  [pred-graph] Skipping P7 — no server-test split (config.GLOBAL_CHECK_RATIO = 0)"); return
    fig, axes = plt.subplots(len(rows), 3, figsize=(10.5, 3.3 * len(rows)), squeeze=False)
    for row, info in enumerate(rows):
        ds = info["global_ds"]
        idx, frac = _pick_patch(ds)
        raw, gt, pred = _predict(student, ds, idx, device)
        _show_image(axes[row, 0], raw,
                    f"CID {info['cid']} · {_label(info['subdataset'])}\n"
                    f"{info['domain'].upper()} · {frac*100:.1f}% landslide")
        _show_mask(axes[row, 1], raw, gt, GT_COLOR, "ground truth")
        _show_mask(axes[row, 2], raw, pred, PRED_COLOR, f"global student — IoU {_iou(gt, pred):.1f}%")
    fig.suptitle(f"{tag} — P7: global student on each client's server-test split", y=1.0)
    fig.tight_layout()
    _save(fig, "P7_student_server_test.png")


def run(tag):
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    best_path = os.path.join(config.CHECKPOINT_DIR, f"{tag}_best.pt")
    student = _student(best_path, device)
    if student is None:
        raise FileNotFoundError(f"No best checkpoint at {best_path} — run run_fedlmd.py first.")
    print(f"\n  [pred-graph] student: {best_path}  ->  {GRAPH_DIR}\n")

    cds, _ = build_client_datasets(preprocessed_dir=config.PREPROCESSED_DIR)
    hds    = build_heldout_datasets(preprocessed_dir=config.PREPROCESSED_DIR)

    p1_clients(tag, cds, student, device)
    p2_heldout_zt_vs_ft(tag, hds, student, device)
    p3_error_map(tag, hds, student, device)
    p4_sensor_failure(tag, cds, hds, student, device)
    p5_degradation(tag, hds, student, device)
    p6_best_worst(tag, cds, student, device)
    p7_student_server_test(tag, cds, student, device)
    print(f"\n  All prediction graphs saved to: {GRAPH_DIR}/\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Qualitative prediction figures")
    p.add_argument("--tag", type=str, default="feddf_000_nodef")
    args = p.parse_args()
    run(args.tag)
