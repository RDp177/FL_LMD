"""FL-LMD training loop. Each round the clients train on their own data and predict on
the proxy pool, and the server builds the consensus and distills it into one global student.

Usage: python run_fedlmd.py [--dry-run] [--rounds N] [--student-alpha A] [--proxy-shuffle] [--owner-weight W]
"""

import os, sys, csv, json, random, argparse
import numpy as np
import torch

import config
from data_utils    import (build_client_datasets, build_heldout_datasets,
                           get_dataloader, print_client_summary, IndexedDataset)
from fedlmd_client import FedDFClient
from model         import build_model
from trainer       import distill_train, local_evaluate, counts_to_metrics

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_args():
    p = argparse.ArgumentParser(description="FedDF Landslide Experiment")
    p.add_argument("--rounds",  type=int, default=config.NUM_ROUNDS)
    p.add_argument("--dry-run", action="store_true",
                   help="2 rounds, tiny proxy pool, 1 local epoch — quick smoke test")
    p.add_argument("--student-alpha", type=float, default=config.STUDENT_HARD_ALPHA,
                   help="weight on the real-proxy-mask Dice loss in the STUDENT's "
                        "distillation (0 = original consensus-only)")
    p.add_argument("--proxy-shuffle", action="store_true", default=config.PROXY_SHUFFLE,
                   help="train digest + student on the proxy pool in shuffled order")
    p.add_argument("--owner-weight", type=_owner_weight_arg, default=config.OWNER_WEIGHT,
                   help="owner-weighted consensus: the proxy image's own client gets this weight, "
                        "the other clients share the rest; 'none' = equal weights "
                        f"(default: {config.OWNER_WEIGHT})")
    return p.parse_args()


def _owner_weight_arg(text):
    """--owner-weight value: a number, or 'none' / 'eq' for equal weights."""
    return None if str(text).strip().lower() in ("none", "eq", "equal") else float(text)


def _pct6(m):
    return [f"{m[k]*100:.3f}" for k in ("iou", "f1", "miou", "oa", "precision", "recall")]


def _qual_add(acc, d, p1, y):
    """Accumulate hard counts (p1 > 0.5) and soft-Dice sums for domain d."""
    a = acc.setdefault(d, {"tp": 0, "fp": 0, "fn": 0, "tn": 0,
                           "inter": 0.0, "psum": 0.0, "ysum": 0.0})
    pred, lab = p1 > 0.5, y.bool()
    a["tp"] += int((pred & lab).sum());  a["fp"] += int((pred & ~lab).sum())
    a["fn"] += int((~pred & lab).sum()); a["tn"] += int((~pred & ~lab).sum())
    yf = lab.float()
    a["inter"] += float((p1 * yf).sum()); a["psum"] += float(p1.sum()); a["ysum"] += float(yf.sum())


def _qual_rows(server_round, model_name, acc, names):
    keys = ("tp", "fp", "fn", "tn", "inter", "psum", "ysum")
    total = {k: sum(a[k] for a in acc.values()) for k in keys}
    rows = []
    for label, a in [("ALL", total)] + [(names[d], acc[d]) for d in sorted(acc)]:
        m  = counts_to_metrics(a["tp"], a["fp"], a["fn"], a["tn"])
        sd = (2 * a["inter"] + 1.0) / (a["psum"] + a["ysum"] + 1.0)   # s = 1, as in training
        rows.append([server_round, model_name, label, f"{m['iou']*100:.3f}", f"{sd:.5f}"])
    return rows


def set_seed(s=config.SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


def run(args=None):
    if args is None:
        args = parse_args()

    config.STUDENT_HARD_ALPHA = float(getattr(args, "student_alpha", config.STUDENT_HARD_ALPHA))
    config.PROXY_SHUFFLE      = bool(getattr(args, "proxy_shuffle", config.PROXY_SHUFFLE))
    config.OWNER_WEIGHT       = getattr(args, "owner_weight", config.OWNER_WEIGHT)
    # Each variant gets its own tag so runs never overwrite each other.
    experiment_tag = "feddf_000_nodef"
    if config.STUDENT_HARD_ALPHA > 0:
        experiment_tag += f"_a{config.STUDENT_HARD_ALPHA:g}"
    if config.PROXY_SHUFFLE:
        experiment_tag += "_shuf"
    if config.OWNER_WEIGHT is not None:
        experiment_tag += f"_w{config.OWNER_WEIGHT:g}"

    if getattr(args, "dry_run", False):
        config.NUM_ROUNDS   = 2
        config.LOCAL_EPOCHS = 1
        config.DISTILL_EPOCHS = 1
        config.STUDENT_DISTILL_EPOCHS = 1
        config.PROXY_POOL_SIZE_PER_CLIENT = 4
        args.rounds = 2
        print("  [dry-run] 2 rounds, 1 local epoch, 1 distill epoch, tiny proxy pool")

    set_seed()
    for d in [config.OUTPUT_DIR, config.CHECKPOINT_DIR, config.RESULTS_DIR, config.LOG_DIR]:
        os.makedirs(d, exist_ok=True)

    print("=" * 65)
    print(f"  FedDF — {experiment_tag}")
    print(f"  Rounds: {args.rounds}  |  Clients: {config.NUM_CLIENTS}")
    print(f"  Student hard-mask alpha: {config.STUDENT_HARD_ALPHA:g}  |  "
          f"proxy order: {'shuffled' if config.PROXY_SHUFFLE else 'fixed'}  |  "
          f"consensus: {'equal weights' if config.OWNER_WEIGHT is None else f'owner weight {config.OWNER_WEIGHT:g}'}")
    print("=" * 65)

    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")

    print("\n[1/5] Building client datasets + proxy pool + held-out sets...")
    client_datasets, proxy_dataset = build_client_datasets(preprocessed_dir=config.PREPROCESSED_DIR)
    print_client_summary(client_datasets)
    heldout_datasets = build_heldout_datasets(preprocessed_dir=config.PREPROCESSED_DIR)

    proxy_loader = get_dataloader(proxy_dataset, shuffle=False, drop_last=False)
    # Training-only shuffled proxy loader (PROXY_SHUFFLE). The consensus uses the fixed order.
    proxy_train_loader = (get_dataloader(IndexedDataset(proxy_dataset), shuffle=True, drop_last=True)
                          if config.PROXY_SHUFFLE else None)
    # Owner (contributing client) of every proxy image, in the fixed proxy order.
    _img_dir_cid = {info["train_ds"].img_dir: info["cid"] for info in client_datasets}
    proxy_owner = np.array([_img_dir_cid[s[0]] for s in proxy_dataset.samples])

    print("[2/5] Building persistent clients (heterogeneous architectures per tier)...")
    clients = []
    for info in client_datasets:
        c = FedDFClient(info, device)
        c.train_loader = get_dataloader(info["train_ds"], shuffle=True,  drop_last=True)
        c.val_loader   = get_dataloader(info["val_ds"],   shuffle=False, drop_last=False)
        c.test_loader  = get_dataloader(info["test_ds"],  shuffle=False, drop_last=False)
        # Global-check split: evaluated with the global student only.
        c.global_loader = (get_dataloader(info["global_ds"], shuffle=False, drop_last=False)
                           if info.get("global_ds") is not None else None)
        c.proxy_loader = proxy_loader
        c.proxy_train_loader = proxy_train_loader
        clients.append(c)

    print("[3/5] Building the server-side global student model...")
    global_student = build_model(config.GLOBAL_STUDENT_ARCHITECTURE,
                                 config.GLOBAL_STUDENT_ENCODER).to(device)

    # Held-out: VAL selects the best round, TEST is logged only, ADAPT is never loaded here.
    heldout_val_loaders  = {h["name"]: get_dataloader(h["val_dataset"],  shuffle=False, drop_last=False)
                            for h in heldout_datasets}
    heldout_test_loaders = {h["name"]: get_dataloader(h["test_dataset"], shuffle=False, drop_last=False)
                            for h in heldout_datasets}

    rounds_csv          = os.path.join(config.RESULTS_DIR, f"{experiment_tag}_rounds.csv")
    clients_csv          = os.path.join(config.RESULTS_DIR, f"{experiment_tag}_clients.csv")
    generalization_csv      = os.path.join(config.RESULTS_DIR, f"{experiment_tag}_generalization_val.csv")
    generalization_test_csv = os.path.join(config.RESULTS_DIR, f"{experiment_tag}_generalization_test.csv")
    client_test_csv         = os.path.join(config.RESULTS_DIR, f"{experiment_tag}_clients_test.csv")
    student_val_csv      = os.path.join(config.RESULTS_DIR, f"{experiment_tag}_student_on_client_val.csv")
    client_pbest_csv    = os.path.join(config.RESULTS_DIR, f"{experiment_tag}_clients_personal_best.csv")
    client_final_csv    = os.path.join(config.RESULTS_DIR, f"{experiment_tag}_clients_final.csv")
    best_path  = os.path.join(config.CHECKPOINT_DIR, f"{experiment_tag}_best.pt")
    meta_path  = os.path.join(config.CHECKPOINT_DIR, f"{experiment_tag}_best_meta.json")
    best_clients_dir = os.path.join(config.CHECKPOINT_DIR, f"{experiment_tag}_best_clients")
    pbest_clients_dir = os.path.join(config.CHECKPOINT_DIR, f"{experiment_tag}_personal_best_clients")
    final_clients_dir = os.path.join(config.CHECKPOINT_DIR, f"{experiment_tag}_final_clients")

    with open(rounds_csv, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["round", "student_distill_loss", "mean_client_val_iou", "mean_client_val_f1",
                                "mean_student_on_client_val_iou", "mean_student_on_client_val_f1"])
    with open(clients_csv, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["round", "cid", "domain", "architecture", "encoder",
                                "loss", "iou", "f1", "miou", "oa", "precision", "recall"])
    # One row each time a client beats its own best val IoU (last row per cid = its best).
    with open(client_pbest_csv, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["round", "cid", "domain", "architecture", "encoder",
                                "val_loss", "val_iou", "val_f1", "val_miou", "val_oa",
                                "val_precision", "val_recall",
                                "test_loss", "test_iou", "test_f1", "test_miou", "test_oa",
                                "test_precision", "test_recall"])
    with open(generalization_csv, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["round", "subdataset", "iou", "f1", "miou", "oa", "precision", "recall"])
    with open(generalization_test_csv, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["round", "subdataset", "iou", "f1", "miou", "oa", "precision", "recall"])
    # Client model and student on the same client TEST split, written at each new best round.
    with open(client_test_csv, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["round", "cid", "domain", "architecture", "encoder",
                                "loss", "iou", "f1", "miou", "oa", "precision", "recall",
                                "student_loss", "student_iou", "student_f1", "student_miou",
                                "student_oa", "student_precision", "student_recall"])
    with open(student_val_csv, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["round", "cid", "domain", "iou", "f1", "miou", "oa", "precision", "recall"])
    # Global student on each client's global-check split, every round (measurement only).
    use_global = all(c.global_loader is not None for c in clients)
    student_global_csv = os.path.join(config.RESULTS_DIR, f"{experiment_tag}_student_on_client_global.csv")
    if use_global:
        with open(student_global_csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["round", "cid", "domain", "loss", "iou", "f1", "miou", "oa",
                                    "precision", "recall"])

    paper_log = config.LOG_PAPER_METRICS
    if paper_log:
        names      = {info["cid"]: info["subdataset"] for info in client_datasets}
        dir_to_cid = {info["train_ds"].img_dir: info["cid"] for info in client_datasets}
        proxy_src  = np.array([dir_to_cid[s[0]] for s in proxy_dataset.samples])
        proxy_masks = torch.cat([m for _, m in proxy_loader]).to(torch.uint8)
        paper_csv = {k: os.path.join(config.RESULTS_DIR, f"{experiment_tag}_{k}.csv")
                     for k in ("clients_train", "clients_test_rounds", "proxy_quality", "proxy_expert")}
        heads = {
            "clients_train":       ["round", "cid", "domain", "train_loss", "digest_loss",
                                    "iou", "f1", "miou", "oa", "precision", "recall"],
            "clients_test_rounds": ["round", "cid", "domain", "loss", "iou", "f1", "miou", "oa",
                                    "precision", "recall", "conf_mean", "conf_landslide"],
            "proxy_quality":       ["round", "model", "source", "iou", "soft_dice"],
            "proxy_expert":        ["round", "cid", "client", "source_cid", "source", "iou"],
        }
        for k, path in paper_csv.items():
            with open(path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(heads[k])

    best = {"round": -1, "iou": -1.0}
    consensus = None   # proxy-pool consensus from the previous round
    mean_student_global_iou = None

    print(f"\n[4/5] Starting FedDF loop ({args.rounds} rounds)...\n")

    # Round 0: untrained global student baseline on held-out data.
    _log_generalization(generalization_csv,      0, global_student, heldout_val_loaders,  device)
    _log_generalization(generalization_test_csv, 0, global_student, heldout_test_loaders, device, quiet=True)

    for server_round in range(1, args.rounds + 1):
        print(f"\n  [FedDF round {server_round}] {len(clients)} clients")

        client_val_metrics = []
        train_rows, test_rows = [], []
        for c in clients:
            digest_loss = None
            if consensus is not None:
                digest_loss = c.distill_from_consensus(consensus)
            train_stats = {} if paper_log else None
            loss, n = c.local_supervised_train(stats=train_stats)
            val_loss, val_metrics, _ = c.evaluate_own_val()
            client_val_metrics.append((c, val_loss, val_metrics))

            if paper_log:
                train_rows.append([server_round, c.cid, c.info["domain"], f"{loss:.6f}",
                                   "" if digest_loss is None else f"{digest_loss:.6f}"]
                                  + _pct6(train_stats))
                ts = {}
                t_loss, t_m, _ = c.evaluate_on(c.test_loader, stats=ts)
                test_rows.append([server_round, c.cid, c.info["domain"], f"{t_loss:.6f}"]
                                 + _pct6(t_m)
                                 + [f"{ts['conf_mean']:.5f}", f"{ts['conf_landslide']:.5f}"])

            if val_metrics["iou"] > c.best_val_iou:
                c.best_val_iou   = val_metrics["iou"]
                c.best_val_round = server_round
                pb_loss, pb_metrics, _ = local_evaluate(c.model, c.test_loader, device)
                with open(client_pbest_csv, "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow([
                        server_round, c.cid, c.info["domain"], c.architecture, c.encoder,
                        f"{val_loss:.6f}",
                        f"{val_metrics['iou']*100:.3f}",  f"{val_metrics['f1']*100:.3f}",
                        f"{val_metrics['miou']*100:.3f}", f"{val_metrics['oa']*100:.3f}",
                        f"{val_metrics['precision']*100:.3f}", f"{val_metrics['recall']*100:.3f}",
                        f"{pb_loss:.6f}",
                        f"{pb_metrics['iou']*100:.3f}",  f"{pb_metrics['f1']*100:.3f}",
                        f"{pb_metrics['miou']*100:.3f}", f"{pb_metrics['oa']*100:.3f}",
                        f"{pb_metrics['precision']*100:.3f}", f"{pb_metrics['recall']*100:.3f}"])
                os.makedirs(pbest_clients_dir, exist_ok=True)
                torch.save(c.model.state_dict(),
                           os.path.join(pbest_clients_dir, f"client_{c.cid}.pt"))

        # Consensus as a running sum over clients (same result as the mean, far less memory).
        consensus = None
        expert_rows = []
        for c in clients:
            pscore = {} if paper_log else None
            probs = c.predict_on_proxy(score=pscore,
                                       domain_ids=proxy_src if paper_log else None)
            if config.OWNER_WEIGHT is not None:
                # Owner-weighted: w on this client's own proxy images, (1 - w)/(K - 1) on the rest.
                w = config.OWNER_WEIGHT
                wvec = np.where(proxy_owner == c.cid, w,
                                (1.0 - w) / (len(clients) - 1)).astype(np.float32)
                probs *= wvec[:, None, None, None]
            if consensus is None:
                consensus = probs.astype(np.float32)
            else:
                consensus += probs
            del probs
            if paper_log:
                for d in sorted(pscore):
                    k = pscore[d]
                    m = counts_to_metrics(k["tp"], k["fp"], k["fn"], k["tn"])
                    expert_rows.append([server_round, c.cid, c.info["subdataset"], d, names[d],
                                        f"{m['iou']*100:.3f}"])
        if config.OWNER_WEIGHT is None:
            consensus /= len(clients)

        if paper_log:
            cacc = {}
            for d in sorted(set(proxy_src.tolist())):
                idx = np.where(proxy_src == d)[0]
                _qual_add(cacc, d, torch.from_numpy(consensus[idx, 1]).to(device),
                          proxy_masks[idx].to(device))

        # Server step: distill the consensus into the global student.
        student_loss = distill_train(global_student, proxy_loader, consensus, device,
                                     epochs=config.STUDENT_DISTILL_EPOCHS,
                                     alpha=config.STUDENT_HARD_ALPHA,
                                     shuffled_loader=proxy_train_loader)

        if paper_log:
            sacc, start = {}, 0
            global_student.eval()
            with torch.no_grad():
                for images, masks in proxy_loader:
                    p1 = torch.softmax(global_student(images.to(device)), dim=1)[:, 1]
                    ids = proxy_src[start:start + len(p1)]
                    for d in sorted(set(ids.tolist())):
                        sel = torch.as_tensor(ids == d, device=device)
                        _qual_add(sacc, d, p1[sel], masks.to(device)[sel])
                    start += len(p1)
            with open(paper_csv["proxy_quality"], "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerows(_qual_rows(server_round, "consensus", cacc, names))
                w.writerows(_qual_rows(server_round, "student", sacc, names))
            for key, rows in (("clients_train", train_rows), ("clients_test_rounds", test_rows),
                              ("proxy_expert", expert_rows)):
                with open(paper_csv[key], "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerows(rows)

        with open(clients_csv, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            for c, val_loss, m in client_val_metrics:
                w.writerow([server_round, c.cid, c.info["domain"], c.architecture, c.encoder,
                           f"{val_loss:.6f}", f"{m['iou']*100:.3f}", f"{m['f1']*100:.3f}",
                           f"{m['miou']*100:.3f}", f"{m['oa']*100:.3f}",
                           f"{m['precision']*100:.3f}", f"{m['recall']*100:.3f}"])

        mean_iou = float(np.mean([m["iou"] for _, _, m in client_val_metrics]))
        mean_f1  = float(np.mean([m["f1"]  for _, _, m in client_val_metrics]))

        student_val_metrics = []
        for c in clients:
            s_loss, s_metrics, _ = local_evaluate(global_student, c.val_loader, device)
            student_val_metrics.append((c, s_metrics))
        with open(student_val_csv, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            for c, m in student_val_metrics:
                w.writerow([server_round, c.cid, c.info["domain"],
                           f"{m['iou']*100:.3f}", f"{m['f1']*100:.3f}",
                           f"{m['miou']*100:.3f}", f"{m['oa']*100:.3f}",
                           f"{m['precision']*100:.3f}", f"{m['recall']*100:.3f}"])
        mean_student_val_iou = float(np.mean([m["iou"] for _, m in student_val_metrics]))
        mean_student_val_f1  = float(np.mean([m["f1"]  for _, m in student_val_metrics]))

        mean_student_global_iou = None
        if use_global:
            student_global_rows = []
            for c in clients:
                g_loss, g_metrics, _ = local_evaluate(global_student, c.global_loader, device)
                student_global_rows.append((c, g_loss, g_metrics))
            with open(student_global_csv, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                for c, g_loss, m in student_global_rows:
                    w.writerow([server_round, c.cid, c.info["domain"], f"{g_loss:.6f}",
                               f"{m['iou']*100:.3f}", f"{m['f1']*100:.3f}",
                               f"{m['miou']*100:.3f}", f"{m['oa']*100:.3f}",
                               f"{m['precision']*100:.3f}", f"{m['recall']*100:.3f}"])
            mean_student_global_iou = float(np.mean([m["iou"] for _, _, m in student_global_rows]))
            print(f"  [global-check] student on clients' global-check split: "
                  f"mean IoU={mean_student_global_iou*100:.2f}%")

        with open(rounds_csv, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([server_round, f"{student_loss:.6f}",
                                    f"{mean_iou*100:.3f}", f"{mean_f1*100:.3f}",
                                    f"{mean_student_val_iou*100:.3f}", f"{mean_student_val_f1*100:.3f}"])
        print(f"  [FedDF round {server_round}] student distill loss={student_loss:.4f}  "
              f"mean client val IoU={mean_iou*100:.2f}%  "
              f"mean student-on-client-val IoU={mean_student_val_iou*100:.2f}%")

        # Held-out: VAL selects the best checkpoint, TEST is logged only.
        mean_val  = _log_generalization(generalization_csv, server_round, global_student,
                                        heldout_val_loaders, device)
        mean_test = _log_generalization(generalization_test_csv, server_round, global_student,
                                        heldout_test_loaders, device, quiet=True)

        if mean_val["iou"] > best["iou"]:
            best["round"]    = server_round
            best["iou"]      = mean_val["iou"]
            best["test_iou"] = mean_test["iou"]
            best["global_check_iou"] = mean_student_global_iou
            torch.save(global_student.state_dict(), best_path)

            client_test_rows = []
            for c in clients:
                t_loss, t_metrics, _ = local_evaluate(c.model,      c.test_loader, device)
                s_loss, s_metrics, _ = local_evaluate(global_student, c.test_loader, device)
                client_test_rows.append((c, t_loss, t_metrics, s_loss, s_metrics))
            with open(client_test_csv, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                for c, t_loss, m, s_loss, s in client_test_rows:
                    w.writerow([server_round, c.cid, c.info["domain"], c.architecture, c.encoder,
                               f"{t_loss:.6f}", f"{m['iou']*100:.3f}", f"{m['f1']*100:.3f}",
                               f"{m['miou']*100:.3f}", f"{m['oa']*100:.3f}",
                               f"{m['precision']*100:.3f}", f"{m['recall']*100:.3f}",
                               f"{s_loss:.6f}", f"{s['iou']*100:.3f}", f"{s['f1']*100:.3f}",
                               f"{s['miou']*100:.3f}", f"{s['oa']*100:.3f}",
                               f"{s['precision']*100:.3f}", f"{s['recall']*100:.3f}"])
            mean_client_test_iou  = float(np.mean([m["iou"] for _, _, m, _, _ in client_test_rows]))
            mean_student_test_iou = float(np.mean([s["iou"] for _, _, _, _, s in client_test_rows]))

            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump({"round": server_round,
                           "selected_on": "heldout_val",
                           "heldout_val_metrics":  mean_val,
                           "heldout_test_metrics": mean_test,
                           "mean_client_test_iou":         mean_client_test_iou,
                           "mean_student_on_client_test_iou": mean_student_test_iou,
                           "mean_student_on_client_global_check_iou": mean_student_global_iou},
                          f, indent=2)

            # Also snapshot every client's own model at this round (used by the post-hoc scripts).
            os.makedirs(best_clients_dir, exist_ok=True)
            for c in clients:
                torch.save(c.model.state_dict(), os.path.join(best_clients_dir, f"client_{c.cid}.pt"))
            print(f"  [generalization] round {server_round} — val IoU={mean_val['iou']*100:.2f}%  "
                  f"test IoU={mean_test['iou']*100:.2f}%  "
                  f"client-test IoU={mean_client_test_iou*100:.2f}% (own) / "
                  f"{mean_student_test_iou*100:.2f}% (student)  [NEW BEST]")
        else:
            print(f"  [generalization] round {server_round} — val IoU={mean_val['iou']*100:.2f}%  "
                  f"test IoU={mean_test['iou']*100:.2f}%")

    print("\n[5/5] Saving results...")

    # Final-round student weights, saved in addition to {tag}_best.pt.
    final_path = os.path.join(config.CHECKPOINT_DIR, f"{experiment_tag}_final.pt")
    torch.save(global_student.state_dict(), final_path)
    print(f"  Final-round student weights: {final_path}")

    # Final round: every client and the student on each client's TEST split.
    print("\n  Final-round client evaluation (round %d, all clients)..." % args.rounds)
    with open(client_final_csv, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["round", "cid", "domain", "architecture", "encoder",
                                "val_loss", "val_iou", "val_f1", "val_miou", "val_oa",
                                "val_precision", "val_recall",
                                "test_loss", "test_iou", "test_f1", "test_miou", "test_oa",
                                "test_precision", "test_recall",
                                "student_test_iou", "student_test_f1", "student_test_miou",
                                "student_test_oa", "student_test_precision", "student_test_recall"])
    os.makedirs(final_clients_dir, exist_ok=True)
    fin_own, fin_stu = [], []
    for c in clients:
        fv_loss, fv, _ = local_evaluate(c.model,       c.val_loader,  device)
        ft_loss, ft, _ = local_evaluate(c.model,       c.test_loader, device)
        _,       fs, _ = local_evaluate(global_student, c.test_loader, device)
        fin_own.append(ft["iou"]); fin_stu.append(fs["iou"])
        with open(client_final_csv, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                args.rounds, c.cid, c.info["domain"], c.architecture, c.encoder,
                f"{fv_loss:.6f}",
                f"{fv['iou']*100:.3f}",  f"{fv['f1']*100:.3f}",
                f"{fv['miou']*100:.3f}", f"{fv['oa']*100:.3f}",
                f"{fv['precision']*100:.3f}", f"{fv['recall']*100:.3f}",
                f"{ft_loss:.6f}",
                f"{ft['iou']*100:.3f}",  f"{ft['f1']*100:.3f}",
                f"{ft['miou']*100:.3f}", f"{ft['oa']*100:.3f}",
                f"{ft['precision']*100:.3f}", f"{ft['recall']*100:.3f}",
                f"{fs['iou']*100:.3f}",  f"{fs['f1']*100:.3f}",
                f"{fs['miou']*100:.3f}", f"{fs['oa']*100:.3f}",
                f"{fs['precision']*100:.3f}", f"{fs['recall']*100:.3f}"])
        torch.save(c.model.state_dict(),
                   os.path.join(final_clients_dir, f"client_{c.cid}.pt"))
    mean_final_own = float(np.mean(fin_own))
    mean_final_stu = float(np.mean(fin_stu))
    print(f"    round {args.rounds} client test IoU: {mean_final_own*100:.2f}% (own) / "
          f"{mean_final_stu*100:.2f}% (student)")
    print(f"    weights: {final_clients_dir}/client_<cid>.pt")

    print("\n  Per-client personal best (selected on own val):")
    print(f"    {'cid':>3}  {'round':>5}  {'val IoU':>8}  subdataset")
    for c in clients:
        print(f"    {c.cid:>3}  {c.best_val_round:>5}  {c.best_val_iou*100:>7.2f}%  {c.info['subdataset']}")
    mean_pbest = float(np.mean([c.best_val_iou for c in clients]))
    print(f"    mean personal-best val IoU: {mean_pbest*100:.2f}%")
    print(f"    weights: {pbest_clients_dir}/client_<cid>.pt")

    # Held-out VAL picked the round, so it must never be reported as a result.
    hist_path = os.path.join(config.RESULTS_DIR, f"{experiment_tag}_history.json")
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump({"experiment_tag": experiment_tag, "rounds": args.rounds,
                  "student_hard_alpha": config.STUDENT_HARD_ALPHA,
                  "proxy_shuffle": config.PROXY_SHUFFLE,
                  "owner_weight": config.OWNER_WEIGHT,
                  "clients": len(clients), "best_round": best["round"],
                  "selected_on": "heldout_val",
                  "heldout_val_iou_SELECTION_ONLY_do_not_report": best["iou"],
                  "heldout_test_iou_REPORT_THIS": best.get("test_iou"),
                  "client_personal_best": {
                      str(c.cid): {"subdataset": c.info["subdataset"],
                                   "round": c.best_val_round,
                                   "val_iou": c.best_val_iou}
                      for c in clients},
                  "mean_client_personal_best_val_iou": mean_pbest,
                  "final_round_mean_client_test_iou":  mean_final_own,
                  "final_round_mean_student_on_client_test_iou": mean_final_stu,
                  "global_check_ratio": config.GLOBAL_CHECK_RATIO,
                  "best_round_mean_student_on_client_global_check_iou": best.get("global_check_iou"),
                  "final_round_mean_student_on_client_global_check_iou": mean_student_global_iou},
                  f, indent=2)

    print(f"\n  ✓ Experiment complete: {experiment_tag}")
    print(f"  Results: {config.RESULTS_DIR}/")
    return clients, global_student


def _log_generalization(csv_path, server_round, global_student, heldout_loaders, device,
                        quiet: bool = False):
    """Append this round's held-out metrics of the global student."""
    rows, agg = [], {k: [] for k in ("iou", "f1", "miou", "oa", "precision", "recall")}
    for name, loader in heldout_loaders.items():
        _, metrics, _ = local_evaluate(global_student, loader, device)
        rows.append((name, metrics))
        for k in agg:
            agg[k].append(metrics[k])

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for name, m in rows:
            w.writerow([server_round, name, f"{m['iou']*100:.3f}", f"{m['f1']*100:.3f}",
                       f"{m['miou']*100:.3f}", f"{m['oa']*100:.3f}",
                       f"{m['precision']*100:.3f}", f"{m['recall']*100:.3f}"])

    mean_m = {k: float(np.mean(agg[k])) for k in agg}
    if server_round == 0 and not quiet:
        print(f"  [generalization] round 0 (pre-training baseline) — mean val IoU={mean_m['iou']*100:.2f}%")
    return mean_m


if __name__ == "__main__":
    run()
