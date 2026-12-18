"""Post-hoc domain adaptation: fine-tune the global student (and an ImageNet control)
on the held-out regions' ADAPT splits and report on their TEST splits.

Usage: python evaluate_domain_adaptation.py --tag TAG
"""

import os, re, csv, argparse

import torch
from torch.utils.data import ConcatDataset

import config
from data_utils import LandslideDataset, get_dataloader, build_heldout_datasets
from model      import build_model, forward
from trainer    import local_evaluate


ADAPT_EPOCHS = config.LOCAL_EPOCHS  # ADAPT is client-sized data, so reuse the main loop's epoch count.


def _slug(name: str) -> str:
    """Filename-safe subdataset name."""
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def _fresh_model(kind: str, best_path: str, device):
    """'student' = best global student checkpoint, 'imagenet' = fresh ImageNet-pretrained model."""
    model = build_model(config.GLOBAL_STUDENT_ARCHITECTURE, config.GLOBAL_STUDENT_ENCODER).to(device)
    if kind == "student":
        model.load_state_dict(torch.load(best_path, map_location=device))
    return model


def _finetune_and_eval(model, train_loader, val_loader, test_loader, device,
                       epoch_rows=None, epoch_key=None):
    """Fine-tune on ADAPT and measure VAL and TEST before and after."""
    _, zs_val,  _ = local_evaluate(model, val_loader,  device)
    _, zs_test, _ = local_evaluate(model, test_loader, device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LR,
                                  weight_decay=config.WEIGHT_DECAY)
    for ep in range(1, ADAPT_EPOCHS + 1):
        model.train()
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            _, loss = forward(model, images, masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.DP_MAX_GRAD_NORM)
            optimizer.step()
        # Per-epoch VAL only (TEST never decides the epoch budget).
        if epoch_rows is not None:
            _, ev, _ = local_evaluate(model, val_loader, device)
            epoch_rows.append({"key": epoch_key, "epoch": ep,
                               "val_iou": ev["iou"], "val_f1": ev["f1"]})

    _, ft_val,  _ = local_evaluate(model, val_loader,  device)
    _, ft_test, _ = local_evaluate(model, test_loader, device)
    return zs_val, zs_test, ft_val, ft_test


def run(tag: str):
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    best_path = os.path.join(config.CHECKPOINT_DIR, f"{tag}_best.pt")
    if not os.path.exists(best_path):
        raise FileNotFoundError(f"No best checkpoint found at {best_path}.")

    print(f"\n  [domain-adapt] tag={tag}  ADAPT_EPOCHS={ADAPT_EPOCHS}")
    print(f"  [domain-adapt] Loaded best global student checkpoint: {best_path}")

    adapted_dir = os.path.join(config.CHECKPOINT_DIR, f"{tag}_adapted")
    os.makedirs(adapted_dir, exist_ok=True)

    # Fine-tune on ADAPT, report TEST. VAL is never trained on (it selected the checkpoint).
    splits = {}
    for h in build_heldout_datasets(preprocessed_dir=config.PREPROCESSED_DIR):
        splits[h["name"]] = {"img_dir": h["img_dir"], "mask_dir": h["mask_dir"],
                             "train_f": h["adapt_f"], "val_f": h["val_f"],
                             "test_f": h["test_f"]}
        print(f"  [domain-adapt] {h['name']}: {h['n_adapt']} adapt(train) / "
              f"{h['n_val']} val / {h['n_test']} test")

    individual_results = []
    epoch_rows = []
    together_results   = []

    # Individual: each held-out subdataset adapted on its own.
    print(f"\n[1/2] Individual per-subdataset adaptation (student-init vs. ImageNet-init control)...")
    for name, sp in splits.items():
        train_ds  = LandslideDataset(sp["img_dir"], sp["mask_dir"], sp["train_f"], train=True)
        val_ds    = LandslideDataset(sp["img_dir"], sp["mask_dir"], sp["val_f"],   train=False)
        test_ds   = LandslideDataset(sp["img_dir"], sp["mask_dir"], sp["test_f"],  train=False)
        train_ldr = get_dataloader(train_ds, shuffle=True,  drop_last=True)
        val_ldr   = get_dataloader(val_ds,   shuffle=False, drop_last=False)
        test_ldr  = get_dataloader(test_ds,  shuffle=False, drop_last=False)

        for kind in ("student", "imagenet"):
            model = _fresh_model(kind, best_path, device)
            zs_v, zs_t, ft_v, ft_t = _finetune_and_eval(
                model, train_ldr, val_ldr, test_ldr, device,
                epoch_rows=epoch_rows, epoch_key=f"{name}|{kind}")
            torch.save(model.state_dict(),
                       os.path.join(adapted_dir, f"{kind}_{_slug(name)}.pt"))
            print(f"  [individual/{kind:8s}] {name:<30} "
                  f"ZT val={zs_v['iou']*100:6.2f}% test={zs_t['iou']*100:6.2f}%  ->  "
                  f"FT val={ft_v['iou']*100:6.2f}% test={ft_t['iou']*100:6.2f}%  "
                  f"(Δtest={(ft_t['iou']-zs_t['iou'])*100:+.2f})")
            individual_results.append({
                "subdataset": name, "init": kind,
                "train_n": len(sp["train_f"]), "val_n": len(sp["val_f"]),
                "test_n": len(sp["test_f"]),
                "zs_val": zs_v, "zs_test": zs_t, "ft_val": ft_v, "ft_test": ft_t,
            })

    # Together: all 5 ADAPT parts pooled into one adaptation.
    print(f"\n[2/2] Joint adaptation — all 5 held-out subdatasets pooled together...")
    combined_train_ds = ConcatDataset([
        LandslideDataset(sp["img_dir"], sp["mask_dir"], sp["train_f"], train=True)
        for sp in splits.values()
    ])
    combined_val_ds = ConcatDataset([
        LandslideDataset(sp["img_dir"], sp["mask_dir"], sp["val_f"], train=False)
        for sp in splits.values()
    ])
    combined_test_ds = ConcatDataset([
        LandslideDataset(sp["img_dir"], sp["mask_dir"], sp["test_f"], train=False)
        for sp in splits.values()
    ])
    combined_train_ldr = get_dataloader(combined_train_ds, shuffle=True,  drop_last=True)
    combined_val_ldr   = get_dataloader(combined_val_ds,   shuffle=False, drop_last=False)
    combined_test_ldr  = get_dataloader(combined_test_ds,  shuffle=False, drop_last=False)

    for kind in ("student", "imagenet"):
        model = _fresh_model(kind, best_path, device)
        zs_v, zs_t, ft_v, ft_t = _finetune_and_eval(
            model, combined_train_ldr, combined_val_ldr, combined_test_ldr, device,
            epoch_rows=epoch_rows, epoch_key=f"JOINT_all5|{kind}")
        torch.save(model.state_dict(), os.path.join(adapted_dir, f"{kind}_JOINT_all5.pt"))
        print(f"  [together/{kind:8s}]  COMBINED (all 5)              "
              f"ZT val={zs_v['iou']*100:6.2f}% test={zs_t['iou']*100:6.2f}%  ->  "
              f"FT val={ft_v['iou']*100:6.2f}% test={ft_t['iou']*100:6.2f}%  "
              f"(Δtest={(ft_t['iou']-zs_t['iou'])*100:+.2f})")
        together_results.append({
            "subdataset": "COMBINED", "init": kind,
            "train_n": len(combined_train_ds), "val_n": len(combined_val_ds),
            "test_n": len(combined_test_ds),
            "zs_val": zs_v, "zs_test": zs_t, "ft_val": ft_v, "ft_test": ft_t,
        })

        for name, sp in splits.items():
            val_ds   = LandslideDataset(sp["img_dir"], sp["mask_dir"], sp["val_f"],  train=False)
            test_ds  = LandslideDataset(sp["img_dir"], sp["mask_dir"], sp["test_f"], train=False)
            _, mv, _ = local_evaluate(model, get_dataloader(val_ds,  shuffle=False, drop_last=False), device)
            _, mt, _ = local_evaluate(model, get_dataloader(test_ds, shuffle=False, drop_last=False), device)
            print(f"  [together/{kind:8s}]  {name:<30} (joint model) "
                  f"val={mv['iou']*100:6.2f}% test={mt['iou']*100:6.2f}%")
            together_results.append({
                "subdataset": name, "init": f"{kind}_joint",
                "train_n": len(combined_train_ds), "val_n": len(sp["val_f"]),
                "test_n": len(sp["test_f"]),
                "zs_val": None, "zs_test": None, "ft_val": mv, "ft_test": mt,
            })

    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    # TEST columns are reported, VAL columns are diagnostic.
    METRICS = ["iou", "f1", "miou", "oa", "precision", "recall"]
    HEADER = (["subdataset", "init", "train_n", "val_n", "test_n"]
              + [f"zs_val_{m}"  for m in METRICS] + [f"zs_test_{m}"  for m in METRICS]
              + [f"ft_val_{m}"  for m in METRICS] + [f"ft_test_{m}"  for m in METRICS])

    def _cells(d):
        return ["" for _ in METRICS] if d is None else [f"{d[m]*100:.3f}" for m in METRICS]

    def _write(path, results):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(HEADER)
            for r in results:
                w.writerow([r["subdataset"], r["init"], r["train_n"], r["val_n"], r["test_n"]]
                           + _cells(r["zs_val"])  + _cells(r["zs_test"])
                           + _cells(r["ft_val"])  + _cells(r["ft_test"]))

    ind_path = os.path.join(config.RESULTS_DIR, f"{tag}_domain_adapt_individual.csv")
    tog_path = os.path.join(config.RESULTS_DIR, f"{tag}_domain_adapt_together.csv")
    ep_path  = os.path.join(config.RESULTS_DIR, f"{tag}_domain_adapt_epochs.csv")
    _write(ind_path, individual_results)
    _write(tog_path, together_results)

    with open(ep_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subdataset", "init", "epoch", "val_iou", "val_f1"])
        for r in epoch_rows:
            sub, kind = r["key"].split("|")
            w.writerow([sub, kind, r["epoch"],
                        f"{r['val_iou']*100:.3f}", f"{r['val_f1']*100:.3f}"])

    print(f"\n  Saved: {ind_path}")
    print(f"  Saved: {tog_path}")
    print(f"  Saved: {ep_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Post-hoc domain-adaptation test: fine-tune on ADAPT 50%, "
                                            "report val+test, individual + joint, with ImageNet control")
    p.add_argument("--tag", type=str, required=True)
    args = p.parse_args()
    run(args.tag)
