"""Datasets and source-image-level splits for the 11 training clients, the shared
proxy pool and the 5 held-out regions."""

import os
import random
import re
from collections import defaultdict
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.transforms.functional as TF

import config


def _img_transform(train: bool):
    # Only photometric transforms here. Flips and crop are applied with the mask in LandslideDataset.
    ops = [T.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE))]
    if train:
        ops += [
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        ]
    ops += [
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
    ]
    return T.Compose(ops)


def _mask_transform():
    return T.Resize(
        (config.IMAGE_SIZE, config.IMAGE_SIZE),
        interpolation=T.InterpolationMode.NEAREST,
    )


class LandslideDataset(Dataset):
    """Single-client dataset backed by one subdataset folder."""

    def __init__(self, img_dir: str, mask_dir: str, file_list: list, train: bool = True):
        self.img_dir  = img_dir
        self.mask_dir = mask_dir
        self.files    = file_list
        self.train    = train
        self.img_tf   = _img_transform(train)
        self.mask_tf  = _mask_transform()

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        img  = Image.open(os.path.join(self.img_dir, fname)).convert("RGB")
        mask_path = os.path.join(self.mask_dir, fname)
        if not os.path.exists(mask_path):
            alt = fname[:-4] + (".TIF" if fname.lower().endswith(".tif") else ".tif")
            mask_path = os.path.join(self.mask_dir, alt)
        mask = Image.open(mask_path).convert("L")

        # Same random flips/crop for image and mask, so labels stay aligned.
        if self.train:
            if random.random() < 0.5:
                img, mask = TF.hflip(img), TF.hflip(mask)
            if random.random() < 0.3:
                img, mask = TF.vflip(img), TF.vflip(mask)
            if random.random() < 0.3:
                i, j, h, w = T.RandomCrop.get_params(
                    img, output_size=(int(config.IMAGE_SIZE * 0.8),
                                      int(config.IMAGE_SIZE * 0.8))
                )
                img  = TF.crop(img,  i, j, h, w)
                mask = TF.crop(mask, i, j, h, w)

        img  = self.img_tf(img)
        mask = self.mask_tf(mask)
        mask = torch.from_numpy(np.array(mask, dtype=np.int64))
        mask = (mask > 0).long()
        return img, mask


class ProxyDataset(Dataset):
    """Proxy pool from all 11 clients; each sample carries its own image and mask directories."""

    def __init__(self, samples: list, train: bool = False):
        # samples: list of (img_dir, mask_dir, filename)
        self.samples = samples
        self.train   = train
        self.img_tf  = _img_transform(train)
        self.mask_tf = _mask_transform()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_dir, mask_dir, fname = self.samples[idx]
        img  = Image.open(os.path.join(img_dir, fname)).convert("RGB")
        mask_path = os.path.join(mask_dir, fname)
        if not os.path.exists(mask_path):
            alt = fname[:-4] + (".TIF" if fname.lower().endswith(".tif") else ".tif")
            mask_path = os.path.join(mask_dir, alt)
        mask = Image.open(mask_path).convert("L")

        img  = self.img_tf(img)
        mask = self.mask_tf(mask)
        mask = torch.from_numpy(np.array(mask, dtype=np.int64))
        mask = (mask > 0).long()
        return img, mask


class IndexedDataset(Dataset):
    """Proxy pool items plus their index, so a shuffled loader can fetch each image's consensus row."""

    def __init__(self, ds: Dataset):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        img, mask = self.ds[idx]
        return img, mask, idx


_IMG_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}


def _list_preprocessed_files(img_dir: str, mask_dir: str) -> list:
    if not os.path.isdir(img_dir) or not os.path.isdir(mask_dir):
        return []
    img_stems  = {os.path.splitext(f)[0] for f in os.listdir(img_dir)
                  if os.path.splitext(f)[1].lower() in _IMG_EXTS}
    mask_stems = {os.path.splitext(f)[0] for f in os.listdir(mask_dir)
                  if os.path.splitext(f)[1].lower() in _IMG_EXTS}
    common = sorted(img_stems & mask_stems)
    return [s + ".png" for s in common]


def _group_by_source(files: list) -> dict:
    src_groups: dict = defaultdict(list)
    for f in files:
        stem = re.sub(r"_\d{5}(\.png)?$", "", f)
        src_groups[stem].append(f)
    return src_groups


def _source_split(files: list, rng: random.Random):
    """Source-image-level train/val/test split (no leakage between splits)."""
    train_f, val_f, test_f = _source_split_n(
        files, rng,
        [1.0 - config.VAL_RATIO - config.TEST_RATIO,
         config.VAL_RATIO,
         config.TEST_RATIO])
    return train_f, val_f, test_f


def _split_global_check(val_f: list, test_f: list, key: str):
    """Split the non-train part into val, test and global-check at source-image level."""
    g     = config.GLOBAL_CHECK_RATIO
    share = config.VAL_RATIO + config.TEST_RATIO
    if g <= 0:
        return val_f, test_f, []
    if g >= share:
        raise ValueError(f"GLOBAL_CHECK_RATIO={g} must be below VAL_RATIO + TEST_RATIO = {share}")
    keep = (share - g) / share
    fracs = [config.VAL_RATIO * keep / share, config.TEST_RATIO * keep / share, g / share]
    local_rng = random.Random(f"{config.SEED}:global-check:{key}")
    val_f, test_f, global_f = _source_split_n(val_f + test_f, local_rng, fracs)
    return val_f, test_f, global_f


def _carve_proxy(train_f: list, rng: random.Random, n_proxy: int):
    """Carve n_proxy images out of train_f (source-image-level), returning (remaining_train_f, proxy_f)."""
    src_groups = _group_by_source(train_f)
    src_keys = sorted(src_groups.keys())
    rng.shuffle(src_keys)

    proxy_f, remaining = [], []
    for k in src_keys:
        if len(proxy_f) < n_proxy:
            proxy_f.extend(src_groups[k])
        else:
            remaining.extend(src_groups[k])

    if len(proxy_f) > n_proxy:
        overflow  = proxy_f[n_proxy:]
        proxy_f   = proxy_f[:n_proxy]
        remaining = overflow + remaining

    return remaining, proxy_f


def build_client_datasets(preprocessed_dir: str = None):
    """Build the 11 client datasets and the proxy pool."""
    preprocessed_dir = preprocessed_dir or config.PREPROCESSED_DIR
    rng = random.Random(config.SEED)

    if not os.path.isdir(preprocessed_dir):
        raise FileNotFoundError(f"Preprocessed data directory not found: {preprocessed_dir}")

    all_subdatasets = sorted([
        d for d in os.listdir(preprocessed_dir)
        if os.path.isdir(os.path.join(preprocessed_dir, d, "img"))
        and os.path.isdir(os.path.join(preprocessed_dir, d, "mask"))
    ])
    missing = [s for s in config.TRAIN_SUBDATASETS if s not in all_subdatasets]
    if missing:
        raise RuntimeError(f"TRAIN_SUBDATASETS names not found in {preprocessed_dir}:\n  {missing}")
    subdatasets = [s for s in all_subdatasets if s in config.TRAIN_SUBDATASETS]

    print(f"\n  [data] Found {len(all_subdatasets)} preprocessed subdatasets, "
          f"using {len(subdatasets)} as training clients")

    client_datasets = []
    proxy_samples    = []
    for cid, sub in enumerate(subdatasets):
        img_dir  = os.path.join(preprocessed_dir, sub, "img")
        mask_dir = os.path.join(preprocessed_dir, sub, "mask")
        files    = _list_preprocessed_files(img_dir, mask_dir)

        train_f, val_f, test_f = _source_split(files, rng)
        val_f, test_f, global_f = _split_global_check(val_f, test_f, sub)
        train_f, proxy_f = _carve_proxy(train_f, rng, config.PROXY_POOL_SIZE_PER_CLIENT)
        proxy_samples.extend([(img_dir, mask_dir, f) for f in proxy_f])

        print(f"  [data]   {sub:<35} {len(train_f):>5} train / {len(val_f):>4} val "
              f"/ {len(test_f):>4} test / {len(global_f):>4} global-check / {len(proxy_f):>3} -> proxy")

        domain = "uav" if "uav" in sub.lower() else "sat"
        arch, encoder = config.TIER_MODEL_MAP[sub]

        client_datasets.append({
            "cid":         cid,
            "subdataset":  sub,
            "domain":      domain,
            "architecture": arch,
            "encoder":      encoder,
            "train_ds":    LandslideDataset(img_dir, mask_dir, train_f, train=True),
            "val_ds":      LandslideDataset(img_dir, mask_dir, val_f,   train=False),
            "test_ds":     LandslideDataset(img_dir, mask_dir, test_f,  train=False),
            "n_train":     len(train_f),
            "n_val":       len(val_f),
            "n_test":      len(test_f),
            "global_ds":   LandslideDataset(img_dir, mask_dir, global_f, train=False) if global_f else None,
            "n_global":    len(global_f),
        })

    proxy_dataset = ProxyDataset(proxy_samples, train=False)
    print(f"  [data]   proxy pool: {len(proxy_samples)} images "
          f"({config.PROXY_POOL_SIZE_PER_CLIENT} per client x {len(subdatasets)} clients)")

    return client_datasets, proxy_dataset


def _slice_by_fracs(items: list, fracs: list) -> list:
    """Patch-level fallback used only when a subdataset has fewer source images than parts requested."""
    n = len(items)
    if n < len(fracs):
        return [items[i:i + 1] for i in range(len(fracs))]

    counts = [max(1, int(n * f)) for f in fracs[:-1]]
    while sum(counts) >= n:
        i = counts.index(max(counts))
        if counts[i] > 1:
            counts[i] -= 1
        else:
            break

    out, start = [], 0
    for c in counts:
        out.append(items[start:start + c])
        start += c
    out.append(items[start:])
    return out


def _source_split_n(files: list, rng: random.Random, fracs: list) -> list:
    """Source-image-level split into len(fracs) parts; the last part absorbs the remainder."""
    src_groups = _group_by_source(files)
    src_keys = sorted(src_groups.keys())
    rng.shuffle(src_keys)
    n_src = len(src_keys)

    if n_src < len(fracs):
        # Too few source images: fall back to a patch-level split (warns, may leak).
        print(f"  [data]   *** WARNING: only {n_src} source image(s) for "
              f"{len(fracs)} splits — falling back to PATCH-level split. "
              f"Overlapping patches WILL span splits (leakage). ***")
        shuffled = files[:]
        rng.shuffle(shuffled)
        return _slice_by_fracs(shuffled, fracs)

    # Largest-remainder (Hamilton) apportionment of source images to the parts.
    exact  = [n_src * f for f in fracs]
    counts = [max(1, int(e)) for e in exact]
    leftover = n_src - sum(counts)
    if leftover > 0:                         # hand out by largest fraction
        order = sorted(range(len(fracs)), key=lambda i: exact[i] - int(exact[i]),
                       reverse=True)
        for k in range(leftover):
            counts[order[k % len(order)]] += 1
    while sum(counts) > n_src:               # over-allocated by the max(1,...)
        i = counts.index(max(counts))
        if counts[i] > 1:
            counts[i] -= 1
        else:
            break

    out, start = [], 0
    for c in counts:
        out.append([f for k in src_keys[start:start + c] for f in src_groups[k]])
        start += c
    return out


def _source_split_two(files: list, rng: random.Random, first_ratio: float):
    """Source-image-level two-way split, returning (first_f, second_f)."""
    first_f, second_f = _source_split_n(files, rng, [first_ratio, 1.0 - first_ratio])
    return first_f, second_f


def build_heldout_datasets(preprocessed_dir: str = None) -> list:
    """Build the 5 held-out subdatasets, each split VAL/ADAPT/TEST at source-image level."""
    preprocessed_dir = preprocessed_dir or config.PREPROCESSED_DIR
    rng = random.Random(config.SEED)

    all_subdatasets = {
        d for d in os.listdir(preprocessed_dir)
        if os.path.isdir(os.path.join(preprocessed_dir, d, "img"))
        and os.path.isdir(os.path.join(preprocessed_dir, d, "mask"))
    }
    missing = [s for s in config.HELDOUT_SUBDATASETS if s not in all_subdatasets]
    if missing:
        raise RuntimeError(f"HELDOUT_SUBDATASETS names not found in {preprocessed_dir}:\n  {missing}")

    heldout = []
    for name in config.HELDOUT_SUBDATASETS:
        img_dir  = os.path.join(preprocessed_dir, name, "img")
        mask_dir = os.path.join(preprocessed_dir, name, "mask")
        files    = _list_preprocessed_files(img_dir, mask_dir)
        # TEST is last so it absorbs the rounding remainder.
        val_f, adapt_f, test_f = _source_split_n(
            files, rng,
            [config.HELDOUT_VAL_RATIO,
             config.HELDOUT_ADAPT_RATIO,
             1.0 - config.HELDOUT_VAL_RATIO - config.HELDOUT_ADAPT_RATIO])
        domain   = "uav" if "uav" in name.lower() else "sat"
        heldout.append({
            "name": name, "domain": domain,
            "val_dataset":   LandslideDataset(img_dir, mask_dir, val_f,   train=False),
            "adapt_dataset": LandslideDataset(img_dir, mask_dir, adapt_f, train=False),
            "test_dataset":  LandslideDataset(img_dir, mask_dir, test_f,  train=False),
            "n_val": len(val_f), "n_adapt": len(adapt_f),
            "n_test": len(test_f), "n": len(files),
            # Raw file lists so post-hoc scripts can rebuild exactly these splits.
            "img_dir": img_dir, "mask_dir": mask_dir,
            "val_f": val_f, "adapt_f": adapt_f, "test_f": test_f,
        })
        print(f"  [data]   held-out: {name:<35} {len(val_f):>4} val / "
              f"{len(adapt_f):>4} adapt / {len(test_f):>4} test  ({len(files)} total)")

    return heldout


def get_dataloader(dataset: Dataset, shuffle: bool = False, drop_last: bool = False) -> DataLoader:
    """DataLoader with 2 persistent workers (use drop_last=True when training with BatchNorm)."""
    return DataLoader(
        dataset, batch_size=config.BATCH_SIZE, shuffle=shuffle,
        num_workers=2, pin_memory=True, drop_last=drop_last,
        persistent_workers=True,
    )


def print_client_summary(client_datasets: list):
    uav = sum(1 for c in client_datasets if c["domain"] == "uav")
    sat = len(client_datasets) - uav
    total_train = sum(c["n_train"] for c in client_datasets)
    total_val   = sum(c["n_val"]   for c in client_datasets)
    total_test  = sum(c["n_test"]  for c in client_datasets)
    total_glob  = sum(c.get("n_global", 0) for c in client_datasets)

    print("\n" + "=" * 95)
    print(f"  FL CLIENT SUMMARY — {len(client_datasets)} clients  (UAV: {uav}  SAT: {sat})")
    print("=" * 95)
    print(f"  {'CID':<4} {'Subdataset':<32} {'Domain':<5} {'Train':>6} {'Val':>5} {'Test':>5} {'GlobC':>6} {'Arch/Encoder':<20}")
    print("  " + "-" * 87)
    for c in client_datasets:
        name = c["subdataset"][:30] + ".." if len(c["subdataset"]) > 30 else c["subdataset"]
        arch_str = f"{c['architecture']}/{c['encoder']}"
        print(f"  {c['cid']:<4} {name:<32} {c['domain']:<5} {c['n_train']:>6} "
              f"{c['n_val']:>5} {c['n_test']:>5} {c.get('n_global', 0):>6} {arch_str:<20}")
    print("  " + "-" * 87)
    print(f"  {'TOTAL':<41} {total_train:>6} {total_val:>5} {total_test:>5} {total_glob:>6}")
    print("=" * 95 + "\n")
