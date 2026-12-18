"""Owner-weight study from a finished run's checkpoints: consensus quality and
student fine-tuning for each owner weight w.

Usage: python evaluate_owner_weight.py --tag feddf_000_nodef_a0.15_shuf [--weights eq,0.5,0.7,1 --epochs 3]
"""

import os, csv, json, argparse, time
from collections import defaultdict

import numpy as np
import torch

import config
from data_utils import build_client_datasets, build_heldout_datasets, get_dataloader
from evaluate_student_alpha import (METRICS, _Counts, _Indexed, _source_names, _load_clients,
                                    _load_student, _student_pass, _heldout_eval,
                                    _client_test_iou, _finetune)


@torch.no_grad()
def _sum_and_owner(clients, proxy_loader, owner, device):
    """One pass of every client over the fixed-order proxy pool."""
    n, hw = len(owner), config.IMAGE_SIZE
    S = np.zeros((n, hw, hw), np.float32)
    P = np.zeros((n, hw, hw), np.float32)
    for k, m in enumerate(clients):
        start = 0
        for images, _ in proxy_loader:
            p1 = torch.softmax(m(images.to(device)), dim=1)[:, 1].cpu().numpy()
            end = start + len(p1)
            S[start:end] += p1
            own = owner[start:end] == k
            if own.any():
                P[start:end][own] = p1[own]
            start = end
    return S, P


def _coef(w, k):
    """C_w = a * P_owner + b * S (S includes the owner, hence a = w - b)."""
    b = (1.0 - w) / (k - 1)
    return w - b, b


def _score(S, P, masks, sources, w, k):
    a, b = _coef(w, k)
    tot, per = _Counts(), defaultdict(_Counts)
    for i in range(len(sources)):
        c = torch.from_numpy(a * P[i] + b * S[i])
        tot.add(c, masks[i])
        per[sources[i]].add(c, masks[i])
    return tot, per


def _wlabel(w, k):
    return "equal (1/11)" if abs(w - 1.0 / k) < 1e-9 else f"{w:g}"


def run(tag, weights, epochs, alpha=None, shuffle=None, do_check=True, do_grid=True):
    t0 = time.time()
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    ck = config.CHECKPOINT_DIR
    paths = {"best_student": os.path.join(ck, f"{tag}_best.pt"),
             "best_clients": os.path.join(ck, f"{tag}_best_clients"),
             "final_clients": os.path.join(ck, f"{tag}_final_clients")}
    missing = [p for p in paths.values() if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError("Missing checkpoint(s):\n  " + "\n  ".join(missing))

    # The run's own student settings, unless overridden.
    hist = {}
    hpath = os.path.join(config.RESULTS_DIR, f"{tag}_history.json")
    if os.path.exists(hpath):
        with open(hpath, encoding="utf-8") as f:
            hist = json.load(f)
    alpha = float(hist.get("student_hard_alpha", 0.0)) if alpha is None else alpha
    shuffle = bool(hist.get("proxy_shuffle", False)) if shuffle is None else shuffle
    best_round = hist.get("best_round", "best")

    client_datasets, proxy_ds = build_client_datasets(preprocessed_dir=config.PREPROCESSED_DIR)
    heldout = build_heldout_datasets(preprocessed_dir=config.PREPROCESSED_DIR)
    proxy_loader = get_dataloader(proxy_ds, shuffle=False)            # fixed order
    sources = _source_names(proxy_ds)
    dir_to_cid = {c["train_ds"].img_dir: c["cid"] for c in client_datasets}
    owner = np.array([dir_to_cid[s[0]] for s in proxy_ds.samples])
    K = len(client_datasets)
    masks = torch.cat([m for _, m in proxy_loader]).to(torch.uint8)
    val_loaders  = [(h["name"], get_dataloader(h["val_dataset"],  shuffle=False)) for h in heldout]
    test_loaders = [(h["name"], get_dataloader(h["test_dataset"], shuffle=False)) for h in heldout]
    server_test  = [get_dataloader(c["global_ds"], shuffle=False) for c in client_datasets
                    if c.get("global_ds") is not None]
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    print(f"\n  tag={tag}  K={K}  weights={[_wlabel(w, K) for w in weights]}  "
          f"alpha={alpha:g}  proxy order={'shuffled' if shuffle else 'fixed'}")

    clients = _load_clients(client_datasets, paths["best_clients"], device)
    S_best, P_best = _sum_and_owner(clients, proxy_loader, owner, device)
    del clients
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # (1) Consensus check: C_w vs the real proxy masks, no training.
    if do_check:
        print(f"\n[1] Consensus C_w vs the proxy pool's REAL masks (no training)")
        rows = []
        for label in ("best", "final"):
            if label == "best":
                S, P = S_best, P_best
            else:
                clients = _load_clients(client_datasets, paths["final_clients"], device)
                S, P = _sum_and_owner(clients, proxy_loader, owner, device)
                del clients
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
            rnd = best_round if label == "best" else hist.get("rounds", "final")
            print(f"\n  round {rnd} ({label}) clients:   {'w':<14}{'IoU ALL':>9}{'IoU region mean':>17}{'soft-Dice':>11}")
            for w in weights:
                tot, per = _score(S, P, masks, sources, w, K)
                region_mean = float(np.mean([per[s].row()["iou"] for s in per]))
                rows.append({"round": rnd, "w": w, "scope": "ALL", **tot.row()})
                rows.append({"round": rnd, "w": w, "scope": "REGION_MEAN", "n_images": len(sources),
                             "iou": region_mean, "f1": float("nan"), "precision": float("nan"),
                             "recall": float("nan"), "soft_dice": float("nan")})
                for s in sorted(per):
                    rows.append({"round": rnd, "w": w, "scope": s, **per[s].row()})
                print(f"  {'':<33}{_wlabel(w, K):<14}{tot.row()['iou']*100:9.2f}{region_mean*100:17.2f}"
                      f"{tot.row()['soft_dice']:11.4f}")
            if label == "final":
                del S, P
        path = os.path.join(config.RESULTS_DIR, f"{tag}_owner_weight_consensus.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w_ = csv.writer(f)
            w_.writerow(["round", "w", "scope", "n_images", "iou", "f1", "precision", "recall", "soft_dice"])
            for r in rows:
                w_.writerow([r["round"], f"{r['w']:.4f}", r["scope"], r["n_images"]]
                            + ["" if np.isnan(r[k]) else f"{r[k]*100:.3f}"
                               for k in ("iou", "f1", "precision", "recall")]
                            + ["" if np.isnan(r["soft_dice"]) else f"{r['soft_dice']:.5f}"])
        print(f"\n  Saved: {path}")
        print("  (Do not choose w from this table: at w = 1 the consensus IS the owner.)")

    # (2) Student grid: fine-tune the best-round student with C_w for each w.
    if do_grid:
        print(f"\n[2] Student grid: fine-tune the round-{best_round} student {epochs} epoch(s) per w "
              f"with C_w from the round-{best_round} clients")
        shuffled_loader = (get_dataloader(_Indexed(proxy_ds), shuffle=True, drop_last=True)
                           if shuffle else None)
        start_state = torch.load(paths["best_student"], map_location=device)
        results, region_rows, epoch_rows = [], [], []

        def _record(label, model):
            vrows, vmean = _heldout_eval(model, val_loaders, device)
            trows, tmean = _heldout_eval(model, test_loaders, device)
            st = _client_test_iou(model, server_test, device) if server_test else float("nan")
            ptot, _ = _student_pass(model, proxy_loader, sources, device)
            results.append({"w": label, "val": vmean, "test": tmean, "server_test_iou": st,
                            "proxy": ptot.row()})
            for split, rr in (("val", vrows), ("test", trows)):
                for name, m in rr.items():
                    region_rows.append({"w": label, "split": split, "region": name, **m})
            lab = label if isinstance(label, str) else _wlabel(label, K)
            print(f"  w={lab:<13} VAL IoU={vmean['iou']*100:6.2f}%  TEST IoU={tmean['iou']*100:6.2f}%  "
                  f"server-test IoU={st*100:6.2f}%  proxy IoU={ptot.row()['iou']*100:6.2f}%")

        _record("untouched", _load_student(paths["best_student"], device))
        for w in weights:
            a, b = _coef(w, K)
            c1 = (a * P_best + b * S_best).astype(np.float32)
            tmp = []
            model = _finetune(start_state, alpha, proxy_loader, c1, epochs, val_loaders, device,
                              tmp, shuffled_loader)
            epoch_rows += [{"w": w, "epoch": r["epoch"], "val_iou": r["val_iou"], "val_f1": r["val_f1"]}
                           for r in tmp]
            _record(w, model)
            del model, c1
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

        def _w(name, header, rows):
            p = os.path.join(config.RESULTS_DIR, f"{tag}_{name}.csv")
            with open(p, "w", newline="", encoding="utf-8") as f:
                cw = csv.writer(f); cw.writerow(header)
                for r in rows:
                    cw.writerow(r)
            print(f"  Saved: {p}")

        def _wl(v):
            return v if isinstance(v, str) else f"{v:.4f}"

        _w("owner_weight_grid",
           ["w", "epochs", "alpha"] + [f"val_{k}" for k in METRICS] + [f"test_{k}" for k in METRICS]
           + ["server_test_iou", "proxy_iou", "proxy_soft_dice"],
           [[_wl(r["w"]), 0 if r["w"] == "untouched" else epochs, f"{alpha:g}"]
            + [f"{r['val'][k]*100:.3f}" for k in METRICS] + [f"{r['test'][k]*100:.3f}" for k in METRICS]
            + [f"{r['server_test_iou']*100:.3f}", f"{r['proxy']['iou']*100:.3f}",
               f"{r['proxy']['soft_dice']:.5f}"] for r in results])
        _w("owner_weight_grid_regions", ["w", "split", "region"] + METRICS,
           [[_wl(r["w"]), r["split"], r["region"]] + [f"{r[k]*100:.3f}" for k in METRICS]
            for r in region_rows])
        _w("owner_weight_grid_epochs", ["w", "epoch", "val_iou", "val_f1"],
           [[f"{r['w']:.4f}", r["epoch"], f"{r['val_iou']*100:.3f}", f"{r['val_f1']*100:.3f}"]
            for r in epoch_rows])

        # Choose on VAL only (ties -> the smaller w).
        grid = [r for r in results if r["w"] != "untouched"]
        best = max(grid, key=lambda r: (round(r["val"]["iou"], 6), -r["w"]))
        ctrl = next((r for r in grid if abs(r["w"] - 1.0 / K) < 1e-9), None)
        print(f"\n  CHOSEN on held-out VAL: w={_wlabel(best['w'], K)}  (VAL {best['val']['iou']*100:.2f}%)  ->  "
              f"REPORT held-out TEST {best['test']['iou']*100:.2f}%, "
              f"server-test {best['server_test_iou']*100:.2f}%")
        if ctrl is not None:
            gain = (best["val"]["iou"] - ctrl["val"]["iou"]) * 100
            print(f"  VAL gain over the equal-weight control: {gain:+.2f} points "
                  f"({'beyond' if gain > 2 else 'within'} the ~2-point run-to-run noise)")

    print(f"\n  Done in {(time.time() - t0) / 60:.1f} min")


def _parse_weights(text, k):
    out = []
    for tok in text.split(","):
        tok = tok.strip().lower()
        out.append(1.0 / k if tok in ("eq", "equal") else float(tok))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Owner-weighted consensus: consensus check + student grid")
    p.add_argument("--tag", default="feddf_000_nodef_a0.15_shuf")
    p.add_argument("--weights", default="eq,0.5,0.6,0.7,0.8,0.9,1",
                   help="comma-separated owner weights w; 'eq' = 1/11, the run's equal weights")
    p.add_argument("--epochs", type=int, default=3,
                   help="fine-tune epochs per w (3 = one round's student step)")
    p.add_argument("--alpha", type=float, default=None,
                   help="real-mask weight in the student loss (default: the run's, from history.json)")
    p.add_argument("--shuffle", choices=("auto", "on", "off"), default="auto",
                   help="proxy order for the fine-tune (default: the run's, from history.json)")
    p.add_argument("--skip-check", action="store_true")
    p.add_argument("--skip-grid", action="store_true")
    a = p.parse_args()
    run(a.tag, _parse_weights(a.weights, config.NUM_CLIENTS), a.epochs, alpha=a.alpha,
        shuffle=None if a.shuffle == "auto" else a.shuffle == "on",
        do_check=not a.skip_check, do_grid=not a.skip_grid)
