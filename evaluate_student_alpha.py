"""Alpha study from a finished run's checkpoints: fine-tune the student with
alpha * Dice(mask) + (1 - alpha) * KD(consensus) for each alpha, plus a proxy diagnostic.

Usage: python evaluate_student_alpha.py --tag feddf_000_nodef [--alphas 0,0.5,1 --epochs 3]
"""

import os, csv, argparse, time
from collections import defaultdict

import numpy as np
import torch

import config
from data_utils import build_client_datasets, build_heldout_datasets, get_dataloader
from model      import build_model, _dice_loss
from trainer    import local_evaluate, _dice_distill_loss

METRICS = ["iou", "f1", "miou", "oa", "precision", "recall"]


class _Counts:
    """Pooled pixel counts and soft-Dice sums."""
    def __init__(self):
        self.tp = self.fp = self.fn = self.tn = 0
        self.inter = self.psum = self.ysum = 0.0
        self.n = 0

    def add(self, p1, y):                      # p1 float (H,W) in [0,1], y long (H,W)
        pred = p1 > 0.5
        lab  = y.bool()
        self.tp += int((pred & lab).sum());  self.fp += int((pred & ~lab).sum())
        self.fn += int((~pred & lab).sum()); self.tn += int((~pred & ~lab).sum())
        yf = y.float()
        self.inter += float((p1 * yf).sum()); self.psum += float(p1.sum())
        self.ysum  += float(yf.sum());         self.n += 1

    def row(self):
        tp, fp, fn = self.tp, self.fp, self.fn
        iou  = tp / (tp + fp + fn) if tp + fp + fn else 0.0
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec  = tp / (tp + fn) if tp + fn else 0.0
        f1   = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        sd   = (2 * self.inter + 1.0) / (self.psum + self.ysum + 1.0)
        return {"n_images": self.n, "iou": iou, "f1": f1, "precision": prec,
                "recall": rec, "soft_dice": sd}


class _Indexed(torch.utils.data.Dataset):
    """Proxy images plus their index, for shuffled loaders."""
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        img, mask = self.ds[i]
        return img, mask, i


def _source_names(proxy_ds):
    """Proxy image index -> the subdataset (client domain) it came from."""
    return [os.path.basename(os.path.dirname(img_dir)) for img_dir, _, _ in proxy_ds.samples]


def _load_clients(client_datasets, ckpt_dir, device):
    models = []
    for c in client_datasets:
        m = build_model(c["architecture"], c["encoder"]).to(device)
        m.load_state_dict(torch.load(os.path.join(ckpt_dir, f"client_{c['cid']}.pt"),
                                     map_location=device))
        m.eval()
        models.append(m)
    return models


def _load_student(path, device):
    m = build_model(config.GLOBAL_STUDENT_ARCHITECTURE, config.GLOBAL_STUDENT_ENCODER).to(device)
    m.load_state_dict(torch.load(path, map_location=device))
    m.eval()
    return m


@torch.no_grad()
def _consensus_pass(clients, proxy_loader, sources, device, keep=False):
    """One pass over the proxy pool: consensus C = mean of the clients' softmax."""
    total, per_src = _Counts(), defaultdict(_Counts)
    kept, idx = [], 0
    for images, masks in proxy_loader:
        images = images.to(device)
        c = None
        for m in clients:                              # running sum — never all at once
            p = torch.softmax(m(images), dim=1)
            c = p if c is None else c + p
        c1 = (c / len(clients))[:, 1].cpu()
        for b in range(c1.shape[0]):
            total.add(c1[b], masks[b])
            per_src[sources[idx + b]].add(c1[b], masks[b])
        if keep:
            kept.append(c1.numpy().astype(np.float32))
        idx += c1.shape[0]
    return total, per_src, (np.concatenate(kept, axis=0) if keep else None)


@torch.no_grad()
def _student_pass(student, proxy_loader, sources, device):
    total, per_src, idx = _Counts(), defaultdict(_Counts), 0
    for images, masks in proxy_loader:
        p1 = torch.softmax(student(images.to(device)), dim=1)[:, 1].cpu()
        for b in range(p1.shape[0]):
            total.add(p1[b], masks[b])
            per_src[sources[idx + b]].add(p1[b], masks[b])
        idx += p1.shape[0]
    return total, per_src


def _heldout_eval(model, loaders, device):
    """Per-region metrics + unweighted mean over the 5 regions (as run_fedlmd.py)."""
    rows = {name: local_evaluate(model, ldr, device)[1] for name, ldr in loaders}
    mean = {k: float(np.mean([m[k] for m in rows.values()])) for k in METRICS}
    return rows, mean


def _client_test_iou(model, client_loaders, device):
    """Unweighted mean IoU over the 11 clients' TEST splits (in-domain)."""
    return float(np.mean([local_evaluate(model, ldr, device)[1]["iou"] for ldr in client_loaders]))


def _finetune(start_state, alpha, proxy_loader, c1_all, epochs, val_loaders, device, epoch_rows,
              shuffled_loader=None):
    """Fresh student from start_state; alpha-blended loss on the proxy pool."""
    torch.manual_seed(config.SEED)
    model = build_model(config.GLOBAL_STUDENT_ARCHITECTURE, config.GLOBAL_STUDENT_ENCODER).to(device)
    model.load_state_dict(start_state)
    opt = torch.optim.AdamW(model.parameters(), lr=config.DISTILL_LR)
    c1_t = torch.from_numpy(c1_all)

    def _step(images, masks, c1):
        target = torch.stack([1.0 - c1, c1], dim=1)
        images, masks = images.to(device), masks.to(device)
        opt.zero_grad()
        logits = model(images)
        loss = (alpha * _dice_loss(logits, masks)
                + (1.0 - alpha) * _dice_distill_loss(logits, target))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.DP_MAX_GRAD_NORM)
        opt.step()

    for ep in range(1, epochs + 1):
        model.train()
        if shuffled_loader is not None:
            for images, masks, idx in shuffled_loader:
                if images.shape[0] < 2:
                    continue
                _step(images, masks, c1_t[idx].to(device))
        else:
            start = 0
            for images, masks in proxy_loader:
                bs = images.shape[0]
                if bs < 2:
                    start += bs
                    continue
                c1 = c1_t[start:start + bs].to(device)
                start += bs
                _step(images, masks, c1)
        _, vmean = _heldout_eval(model, val_loaders, device)
        epoch_rows.append({"alpha": alpha, "epoch": ep, "val_iou": vmean["iou"], "val_f1": vmean["f1"]})
        print(f"    alpha={alpha:<5} epoch {ep}/{epochs}  held-out VAL IoU={vmean['iou']*100:6.2f}%")
    model.eval()
    return model


def run(tag, alphas, epochs, do_diag=True, do_grid=True, shuffle=False):
    t0 = time.time()
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    ck = config.CHECKPOINT_DIR
    paths = {
        "best_student":  os.path.join(ck, f"{tag}_best.pt"),
        "final_student": os.path.join(ck, f"{tag}_final.pt"),
        "best_clients":  os.path.join(ck, f"{tag}_best_clients"),
        "final_clients": os.path.join(ck, f"{tag}_final_clients"),
    }
    need = ["best_student", "best_clients"] + (["final_student", "final_clients"] if do_diag else [])
    missing = [paths[k] for k in need if not os.path.exists(paths[k])]
    if missing:
        raise FileNotFoundError("Missing checkpoint(s):\n  " + "\n  ".join(missing))

    # Same deterministic splits and proxy pool as training (seed 42).
    client_datasets, proxy_ds = build_client_datasets(preprocessed_dir=config.PREPROCESSED_DIR)
    heldout = build_heldout_datasets(preprocessed_dir=config.PREPROCESSED_DIR)
    proxy_loader = get_dataloader(proxy_ds, shuffle=False)       # fixed order, as in training
    sources = _source_names(proxy_ds)
    val_loaders  = [(h["name"], get_dataloader(h["val_dataset"],  shuffle=False)) for h in heldout]
    test_loaders = [(h["name"], get_dataloader(h["test_dataset"], shuffle=False)) for h in heldout]
    client_test  = [get_dataloader(c["test_ds"], shuffle=False) for c in client_datasets]
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    # (a) Diagnostic: consensus and student vs the real proxy masks, best vs final round.
    c1_best = None
    if do_diag:
        print("\n[a] Consensus and student vs. the proxy pool's REAL masks")
        diag = []
        for label, cdir, spath in (("best", paths["best_clients"], paths["best_student"]),
                                   ("final", paths["final_clients"], paths["final_student"])):
            clients = _load_clients(client_datasets, cdir, device)
            tot, per, kept = _consensus_pass(clients, proxy_loader, sources, device,
                                             keep=(label == "best" and do_grid))
            if label == "best":
                c1_best = kept
            del clients
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            student = _load_student(spath, device)
            stot, sper = _student_pass(student, proxy_loader, sources, device)
            del student
            for model_name, t, p in (("consensus", tot, per), ("student", stot, sper)):
                diag.append({"round": label, "model": model_name, "scope": "ALL", **t.row()})
                for src in sorted(p):
                    diag.append({"round": label, "model": model_name, "scope": src, **p[src].row()})
            print(f"  {label:<5}  consensus IoU={tot.row()['iou']*100:6.2f}%  soft-Dice={tot.row()['soft_dice']:.4f}"
                  f"   |   student IoU={stot.row()['iou']*100:6.2f}%  soft-Dice={stot.row()['soft_dice']:.4f}")

        path = os.path.join(config.RESULTS_DIR, f"{tag}_proxy_diagnostic.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["round", "model", "scope", "n_images", "iou", "f1", "precision",
                        "recall", "soft_dice"])
            for r in diag:
                w.writerow([r["round"], r["model"], r["scope"], r["n_images"]]
                           + [f"{r[k]*100:.3f}" for k in ("iou", "f1", "precision", "recall")]
                           + [f"{r['soft_dice']:.5f}"])
        print(f"  Saved: {path}")

        g = {(r["round"], r["model"]): r for r in diag if r["scope"] == "ALL"}
        dc = (g[("final", "consensus")]["iou"] - g[("best", "consensus")]["iou"]) * 100
        ds = (g[("final", "student")]["iou"] - g[("best", "student")]["iou"]) * 100
        print(f"\n  consensus vs masks, best -> final: {dc:+.2f} IoU points")
        print(f"  student   vs masks, best -> final: {ds:+.2f} IoU points")
        print("  Reading: a clear consensus DROP => the teacher is degrading (masks should help).\n"
              "           consensus steady while the student's held-out IoU falls => memorising.")

    # (b) Alpha grid: fine-tune the best-round student for each alpha.
    if do_grid:
        sfx = "_shuffled" if shuffle else ""
        shuffled_loader = (get_dataloader(_Indexed(proxy_ds), shuffle=True, drop_last=True)
                           if shuffle else None)
        print(f"\n[b] Alpha grid {alphas}, {epochs} epoch(s) each, from the best-round student"
              f"  — proxy order: {'SHUFFLED every epoch' if shuffle else 'fixed (as in training)'}")
        if c1_best is None:
            clients = _load_clients(client_datasets, paths["best_clients"], device)
            _, _, c1_best = _consensus_pass(clients, proxy_loader, sources, device, keep=True)
            del clients
        start_state = torch.load(paths["best_student"], map_location=device)

        results, region_rows, epoch_rows = [], [], []

        def _record(label, model):
            vrows, vmean = _heldout_eval(model, val_loaders, device)
            trows, tmean = _heldout_eval(model, test_loaders, device)
            ctest = _client_test_iou(model, client_test, device)
            ptot, _ = _student_pass(model, proxy_loader, sources, device)
            results.append({"alpha": label, "val": vmean, "test": tmean,
                            "client_test_iou": ctest, "proxy": ptot.row()})
            for split, rows in (("val", vrows), ("test", trows)):
                for name, m in rows.items():
                    region_rows.append({"alpha": label, "split": split, "region": name, **m})
            print(f"  alpha={str(label):<9} VAL IoU={vmean['iou']*100:6.2f}%  TEST IoU={tmean['iou']*100:6.2f}%  "
                  f"client-TEST IoU={ctest*100:6.2f}%  proxy IoU={ptot.row()['iou']*100:6.2f}%")

        _record("untouched", _load_student(paths["best_student"], device))
        for a in alphas:
            model = _finetune(start_state, a, proxy_loader, c1_best, epochs, val_loaders, device,
                              epoch_rows, shuffled_loader)
            _record(a, model)
            del model

        def _w(name, header, rows):
            p = os.path.join(config.RESULTS_DIR, f"{tag}_{name}.csv")
            with open(p, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f); w.writerow(header)
                for r in rows:
                    w.writerow(r)
            print(f"  Saved: {p}")

        _w(f"alpha_grid{sfx}",
           ["alpha", "epochs"] + [f"val_{k}" for k in METRICS] + [f"test_{k}" for k in METRICS]
           + ["client_test_iou", "proxy_iou", "proxy_soft_dice"],
           [[r["alpha"], 0 if r["alpha"] == "untouched" else epochs]
            + [f"{r['val'][k]*100:.3f}" for k in METRICS] + [f"{r['test'][k]*100:.3f}" for k in METRICS]
            + [f"{r['client_test_iou']*100:.3f}", f"{r['proxy']['iou']*100:.3f}",
               f"{r['proxy']['soft_dice']:.5f}"] for r in results])
        _w(f"alpha_grid_regions{sfx}", ["alpha", "split", "region"] + METRICS,
           [[r["alpha"], r["split"], r["region"]] + [f"{r[k]*100:.3f}" for k in METRICS]
            for r in region_rows])
        _w(f"alpha_grid_epochs{sfx}", ["alpha", "epoch", "val_iou", "val_f1"],
           [[r["alpha"], r["epoch"], f"{r['val_iou']*100:.3f}", f"{r['val_f1']*100:.3f}"]
            for r in epoch_rows])

        # Choose on VAL only (ties -> the smaller alpha).
        grid = [r for r in results if r["alpha"] != "untouched"]
        best = max(grid, key=lambda r: (round(r["val"]["iou"], 6), -float(r["alpha"])))
        ctrl = next((r for r in grid if float(r["alpha"]) == 0.0), None)
        print(f"\n  CHOSEN on held-out VAL: alpha={best['alpha']}  "
              f"(VAL {best['val']['iou']*100:.2f}%)  ->  REPORT held-out TEST {best['test']['iou']*100:.2f}%")
        if ctrl is not None:
            gain = (best["val"]["iou"] - ctrl["val"]["iou"]) * 100
            print(f"  VAL gain over the alpha=0 control: {gain:+.2f} points "
                  f"({'beyond' if gain > 2 else 'within'} the ~2-point run-to-run noise)")

    print(f"\n  Done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Proxy-mask diagnostic + alpha grid for the global student")
    p.add_argument("--tag", default="feddf_000_nodef")
    p.add_argument("--alphas",
                   default=",".join(f"{a / 20:g}" for a in range(21)),
                   help="comma-separated alpha values (weight on the real-mask loss)")
    p.add_argument("--epochs", type=int, default=3,
                   help="fine-tune epochs per alpha (3 = one round's student step)")
    p.add_argument("--skip-diagnostic", action="store_true")
    p.add_argument("--skip-grid", action="store_true")
    p.add_argument("--shuffle", action="store_true",
                   help="shuffle the proxy order every epoch (consensus matched by index); "
                        "writes *_shuffled.csv so the fixed-order results are kept")
    a = p.parse_args()
    run(a.tag, [float(x) for x in a.alphas.split(",")], a.epochs,
        do_diag=not a.skip_diagnostic, do_grid=not a.skip_grid, shuffle=a.shuffle)
