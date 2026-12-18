"""Local training, evaluation metrics, proxy-pool prediction and consensus distillation."""

import numpy as np
import torch
import torch.nn as nn

import config
from model import forward, _dice_loss


def compute_metrics(preds: np.ndarray, labels: np.ndarray) -> dict:
    """Precision, recall, IoU, F1, mIoU and OA from predictions and labels."""
    preds  = preds.reshape(-1).astype(int)
    labels = labels.reshape(-1).astype(int)

    ious = []
    for cls in range(config.NUM_CLASSES):
        tp = int(((preds == cls) & (labels == cls)).sum())
        fp = int(((preds == cls) & (labels != cls)).sum())
        fn = int(((preds != cls) & (labels == cls)).sum())
        ious.append(tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0)
    miou = float(np.mean(ious))

    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())

    precision = tp / (tp + fp)           if (tp + fp) > 0       else 0.0
    recall    = tp / (tp + fn)           if (tp + fn) > 0       else 0.0
    iou       = tp / (tp + fp + fn)      if (tp + fp + fn) > 0  else 0.0
    f1        = (2 * precision * recall /
                 (precision + recall))   if (precision + recall) > 0 else 0.0
    oa        = (tp + tn) / max(len(preds), 1)

    return dict(precision=precision, recall=recall, iou=iou, f1=f1, miou=miou, oa=oa)


def counts_to_metrics(tp: int, fp: int, fn: int, tn: int) -> dict:
    """Same six definitions as compute_metrics(), from pooled pixel counts."""
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall    = tp / (tp + fn) if tp + fn else 0.0
    iou       = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    iou_bg    = tn / (tn + fn + fp) if tn + fn + fp else 0.0
    f1        = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    oa        = (tp + tn) / max(tp + fp + fn + tn, 1)
    return dict(precision=precision, recall=recall, iou=iou, f1=f1,
                miou=(iou + iou_bg) / 2, oa=oa)


def _add_counts(acc: dict, preds: torch.Tensor, labels: torch.Tensor):
    p, l = preds.bool(), labels.bool()
    acc["tp"] = acc.get("tp", 0) + int((p & l).sum())
    acc["fp"] = acc.get("fp", 0) + int((p & ~l).sum())
    acc["fn"] = acc.get("fn", 0) + int((~p & l).sum())
    acc["tn"] = acc.get("tn", 0) + int((~p & ~l).sum())


def local_train(model: nn.Module, train_loader, device: torch.device, stats: dict = None) -> tuple:
    """Supervised training on the client's own labeled data."""
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)

    total_loss, n_samples = 0.0, 0
    acc = {}
    for ep in range(config.LOCAL_EPOCHS):
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            logits, loss = forward(model, images, masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.DP_MAX_GRAD_NORM)
            optimizer.step()
            total_loss += loss.item() * len(images)
            n_samples  += len(images)
            if stats is not None and ep == config.LOCAL_EPOCHS - 1:
                with torch.no_grad():
                    _add_counts(acc, torch.argmax(logits.detach(), dim=1), masks)

    if stats is not None and acc:
        stats.update(counts_to_metrics(acc["tp"], acc["fp"], acc["fn"], acc["tn"]))
    return total_loss / max(n_samples, 1), n_samples


def local_evaluate(model: nn.Module, val_loader, device: torch.device, stats: dict = None) -> tuple:
    """Evaluate a model on a loader; returns the six metrics (optional confidence stats)."""
    model.eval()
    total_loss, n_samples = 0.0, 0
    all_preds, all_labels = [], []
    s_max = s_pos = 0.0
    n_pix = n_pos = 0

    with torch.no_grad():
        for images, masks in val_loader:
            images, masks = images.to(device), masks.to(device)
            logits, loss = forward(model, images, masks)
            preds = torch.argmax(logits, dim=1)
            total_loss += loss.item() * len(images)
            n_samples  += len(images)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(masks.cpu().numpy())
            if stats is not None:
                probs = torch.softmax(logits, dim=1)
                s_max += float(probs.max(dim=1).values.sum())
                n_pix += preds.numel()
                pos = preds == 1
                s_pos += float(probs[:, 1][pos].sum())
                n_pos += int(pos.sum())

    if stats is not None:
        stats["conf_mean"]      = s_max / max(n_pix, 1)
        stats["conf_landslide"] = s_pos / n_pos if n_pos else float("nan")

    avg_loss  = total_loss / max(n_samples, 1)
    preds_np  = np.concatenate([p.reshape(-1) for p in all_preds])
    labels_np = np.concatenate([l.reshape(-1) for l in all_labels])
    return avg_loss, compute_metrics(preds_np, labels_np), n_samples


def predict_on_proxy(model: nn.Module, proxy_loader, device: torch.device,
                     score: dict = None, domain_ids=None) -> np.ndarray:
    """This client's softmax probabilities on the proxy pool, in the loader's fixed order."""
    model.eval()
    all_probs = []
    start = 0
    with torch.no_grad():
        for images, masks in proxy_loader:
            images = images.to(device)
            logits = model(images)
            probs  = torch.softmax(logits, dim=1)
            all_probs.append(probs.cpu().numpy())
            if score is not None:
                preds = torch.argmax(logits, dim=1).cpu()
                ids = domain_ids[start:start + len(preds)]
                for d in set(int(x) for x in ids):
                    sel = torch.as_tensor([int(x) == d for x in ids])
                    _add_counts(score.setdefault(d, {}), preds[sel], masks[sel])
            start += images.shape[0]
    return np.concatenate(all_probs, axis=0)


def _dice_distill_loss(logits: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """Soft Dice between the predicted and consensus landslide probabilities."""
    probs            = torch.softmax(logits, dim=1)[:, 1]
    target_landslide = target[:, 1]
    intersection = (probs * target_landslide).sum()
    return 1.0 - (2.0 * intersection + smooth) / (
        probs.sum() + target_landslide.sum() + smooth
    )


def distill_train(model: nn.Module, proxy_loader, consensus: np.ndarray,
                  device: torch.device, epochs: int = None,
                  alpha: float = 0.0, shuffled_loader=None) -> float:
    """Train a model to match the consensus soft targets with the soft Dice loss."""
    epochs = epochs if epochs is not None else config.DISTILL_EPOCHS
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.DISTILL_LR)
    consensus_t = torch.from_numpy(consensus).float()

    def _batches():
        if shuffled_loader is not None:
            for images, masks, idx in shuffled_loader:
                yield images, masks, consensus_t[idx]
        else:
            start = 0
            for images, masks in proxy_loader:
                bs = images.shape[0]
                yield images, masks, consensus_t[start:start + bs]
                start += bs

    total_loss, n_batches = 0.0, 0
    for _ in range(epochs):
        for images, masks, target in _batches():
            if images.shape[0] < 2:
                continue   # BatchNorm needs >1 sample per batch in train mode
            target = target.to(device)
            images = images.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss   = _dice_distill_loss(logits, target)
            if alpha > 0:
                loss = alpha * _dice_loss(logits, masks.to(device)) + (1.0 - alpha) * loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.DP_MAX_GRAD_NORM)
            optimizer.step()
            total_loss += loss.item()
            n_batches  += 1

    return total_loss / max(n_batches, 1)
