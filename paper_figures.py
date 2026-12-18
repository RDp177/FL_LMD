"""Extended figure set (F1-F27) from a run's per-round logs. paper_plots.py imports its helpers.

Usage: python paper_figures.py --tag TAG [--metric f1 --conf-round 15] [--model-figures]
"""

import os, csv, json, argparse
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.colors import LinearSegmentedColormap

import config

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
SLOT = ["#2a78d6", "#eb6834", "#1baf7a"]
SLOT5 = SLOT + ["#eda100", "#e87ba4"]
BLUE_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
             "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]

METRIC_LABEL = {"iou": "IoU (%)", "f1": "F1 (%)", "miou": "mIoU (%)", "oa": "OA (%)",
                "precision": "Precision (%)", "recall": "Recall (%)"}

SHORT = {"Hokkaido Iburi-Tobu": "Hokkaido", "Jiuzhai valley (UAV-0.2m)": "Jiuzhai 0.2m",
         "Jiuzhai valley (UAV-0.5m)": "Jiuzhai 0.5m", "Longxi River(SAT)": "Longxi SAT",
         "Longxi River（UAV）": "Longxi UAV", "Mengdong Township": "Mengdong",
         "Moxi town（UAV-0.2m）": "Moxi town 0.2m", "Moxitaidi (SAT)": "Moxitaidi SAT",
         "Moxitaidi (UAV-0.6m)": "Moxitaidi 0.6m", "Tiburon Peninsula（Sentinel）": "Tiburon",
         "palu": "Palu",
         "Moxitaidi (UAV-1m)": "Moxitaidi 1m", "Lombok": "Lombok",
         "Tiburon Peninsula（planet）": "Tiburon planet", "Wenchuan": "Wenchuan",
         "Moxi town（UAV-1m）": "Moxi town 1m"}

PARAMS = {"DeepLabV3+ / ResNet-50": 26_677_842, "U-Net / ResNet-34": 24_436_514,
          "U-Net / MobileNetV2": 6_629_090}

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 9, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.frameon": False,
    "legend.fontsize": 8.5, "lines.linewidth": 1.6,
})


def _short(name):
    return SHORT.get(name, name if len(name) <= 16 else name[:15] + "…")


def _read(tag, key):
    path = os.path.join(config.RESULTS_DIR, f"{tag}_{key}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _style(ax, ygrid=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if ygrid:
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)


def _end_label(ax, x, y, text, color=INK2):
    """Selective direct label at a line's last point (text in ink, not series colour)."""
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points",
                va="center", fontsize=7.5, color=color)


def _end_labels(ax, items, min_gap=4.0):
    """Several end labels on one axis, pushed apart vertically so they never overlap."""
    placed = []
    for x, y, text in sorted(items, key=lambda t: t[1]):
        ty = y if not placed else max(y, placed[-1] + min_gap)
        placed.append(ty)
        ax.text(x, ty, f"  {text}", va="center", fontsize=7.5, color=INK2)


def _save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}.png / .pdf")


def _client_names(tag):
    """cid -> subdataset name, from the expert matrix log (it carries names)."""
    try:
        return {int(r["cid"]): r["client"] for r in _read(tag, "proxy_expert")}
    except FileNotFoundError:
        return {}


def _best_round(tag):
    try:
        with open(os.path.join(config.RESULTS_DIR, f"{tag}_history.json"), encoding="utf-8") as f:
            return int(json.load(f).get("best_round", -1))
    except (OSError, ValueError):
        return -1


def _by_cid(rows, metric):
    out = defaultdict(lambda: ([], []))
    for r in rows:
        if r.get(metric, "") in ("", "nan"):
            continue
        rs, vs = out[int(r["cid"])]
        rs.append(int(r["round"])); vs.append(float(r[metric]))
    return out


def _mark_round(ax, rnd, label=None):
    if rnd > 0:
        ax.axvline(rnd, color=MUTED, linewidth=0.8)
        if label:
            ax.annotate(label, (rnd, 1.0), xycoords=("data", "axes fraction"), xytext=(3, -3),
                        textcoords="offset points", va="top", fontsize=7, color=INK2)


# ── F1 / F2: small multiples, one client per panel ────────────────────────────

def small_multiples(tag, key, metric, title, fname, out_dir, names):
    series = _by_cid(_read(tag, key), metric)
    cids = sorted(series)
    fig, axes = plt.subplots(3, 4, figsize=(10.5, 7.2), sharex=True, sharey=True)
    for ax, cid in zip(axes.flat, cids):
        rs, vs = series[cid]
        ax.plot(rs, vs, color=SLOT[0])
        ax.set_title(f"{cid} · {_short(names.get(cid, f'client {cid}'))}", loc="left")
        _end_label(ax, rs[-1], vs[-1], f"{vs[-1]:.1f}")
        _style(ax)
        ax.set_ylim(0, 100)
    for ax in axes.flat[len(cids):]:
        ax.set_visible(False)
    fig.supxlabel("Communication round", color=INK2, fontsize=9)
    fig.supylabel(METRIC_LABEL[metric], color=INK2, fontsize=9)
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    _save(fig, out_dir, fname)


# ── All 11 clients in ONE graph (F1, F8, F9) ──────────────────────────────────

TIER_ORDER = [("deeplabv3plus", "resnet50"), ("unet", "resnet34"), ("unet", "mobilenet_v2")]
TIER_LABEL = {("deeplabv3plus", "resnet50"): "DeepLabV3+ / ResNet-50",
              ("unet", "resnet34"): "U-Net / ResNet-34",
              ("unet", "mobilenet_v2"): "U-Net / MobileNetV2"}
MARKERS = ["o", "s", "^", "D", "v"]


def _client_styles(names):
    """cid -> dict(color, ls, marker, tier, k): hue by tier, marker by order within it."""
    styles, used = {}, defaultdict(int)
    for cid in sorted(names):
        tier = config.TIER_MODEL_MAP.get(names[cid])
        t = TIER_ORDER.index(tier) if tier in TIER_ORDER else 0
        k = used[t]; used[t] += 1
        styles[cid] = {"color": SLOT[t], "ls": "-", "marker": MARKERS[k % len(MARKERS)],
                       "tier": t, "k": k}
    return styles


def _tier_legend(ax, styles, names, extra=(), **kw):
    """Legend with one column per architecture tier."""
    cols = []
    for t, tier in enumerate(TIER_ORDER):
        items = [(plt.Line2D([], [], color=s["color"], linestyle=s["ls"], marker=s["marker"],
                             markersize=4.5, linewidth=1.4), _short(names[c]))
                 for c, s in sorted(styles.items()) if s["tier"] == t]
        cols.append((TIER_LABEL[tier], items))
    cols += list(extra)
    rows = max(len(items) for _, items in cols) + 1
    blank = plt.Line2D([], [], linestyle="none")
    handles, labels = [], []
    for header, items in cols:
        handles.append(blank); labels.append(header)
        for h, l in items:
            handles.append(h); labels.append(l)
        for _ in range(rows - 1 - len(items)):
            handles.append(blank); labels.append(" ")
    leg = ax.legend(handles, labels, ncol=len(cols), handlelength=3.2, columnspacing=1.6, **kw)
    for txt in leg.get_texts():
        if txt.get_text() in [h for h, _ in cols]:
            txt.set_fontweight("bold"); txt.set_color(INK)
    return leg


def _spread(ys, gap, lo, hi):
    """Label positions in the same order as ys, at least `gap` apart, inside [lo, hi]."""
    order = np.argsort(ys)
    pos = np.asarray(ys, dtype=float)[order]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    if len(pos) and pos[-1] > hi:
        pos[-1] = hi
        for i in range(len(pos) - 2, -1, -1):
            pos[i] = min(pos[i], pos[i + 1] - gap)
    out = np.empty_like(pos); out[order] = np.maximum(pos, lo)
    return out


def _leader_labels(ax, ends, gap, lo, hi, dx=4):
    """Non-overlapping end labels joined to their lines by leaders."""
    ys = _spread([e[1] for e in ends], gap, lo, hi)
    for (x, y, text, col), ty in zip(ends, ys):
        ax.annotate(text, xy=(x, y), xytext=(x + dx, ty), textcoords="data",
                    va="center", fontsize=7, color=INK2, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=col, linewidth=0.6, relpos=(0, 0.5),
                                    shrinkA=0, shrinkB=2))


def all_clients_lines(tag, key, col, ylabel, title, fname, out_dir, names,
                      ylim=None, fmt="{:.1f}", student=None):
    """One graph, 11 client lines."""
    series = _by_cid(_read(tag, key), col)
    styles = _client_styles(names)
    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    ends, top = [], 0.0
    for cid in sorted(series):
        rs, vs = series[cid]
        s = styles.get(cid, {"color": SLOT[0], "ls": "-", "marker": "o", "tier": 0, "k": 0})
        ax.plot(rs, vs, color=s["color"], linestyle=s["ls"], linewidth=1.4,
                marker=s["marker"], markevery=(2 * s["k"], 10), markersize=5,
                markeredgecolor=SURFACE, markeredgewidth=0.6)
        ends.append((rs[-1], vs[-1], f"{_short(names.get(cid, str(cid)))}  {fmt.format(vs[-1])}",
                     s["color"]))
        top = max(top, max(vs))
    extra = ()
    if student is not None:
        rs, vs, label = student
        ax.plot(rs, vs, color=INK, linewidth=2.0)
        ends.append((rs[-1], vs[-1], f"Student  {fmt.format(vs[-1])}", INK))
        top = max(top, max(vs))
        extra = [("Server", [(plt.Line2D([], [], color=INK, linewidth=2.0), label)])]
    lo, hi = ylim if ylim else (0.0, top * 1.08)
    ax.set_ylim(lo, hi)
    ax.set_xlim(0, max(e[0] for e in ends))
    _leader_labels(ax, ends, gap=(hi - lo) * 0.035, lo=lo, hi=hi)
    _mark_round(ax, _best_round(tag), "selected round (held-out VAL)")
    ax.set_xlabel("Communication round"); ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=10)
    _tier_legend(ax, styles, names, extra=extra, loc="upper center",
                 bbox_to_anchor=(0.5, -0.12), fontsize=7.5)
    _style(ax)
    _save(fig, out_dir, fname)


def client_radar_single(tag, out_dir, names):
    """Radar of six TEST metrics for all 11 clients at round 100."""
    final = {int(r["cid"]): r for r in _read(tag, "clients_final")}
    styles = _client_styles(names)
    ang = np.linspace(0, 2 * np.pi, len(RADAR_KEYS), endpoint=False)
    ang_c = np.concatenate([ang, ang[:1]])
    fig = plt.figure(figsize=(8.0, 9.0))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1)
    for cid in sorted(final):
        s = styles.get(cid, {"color": SLOT[0], "ls": "-", "marker": "o", "tier": 0})
        v = [float(final[cid][f"test_{k}"]) for k in RADAR_KEYS]
        ax.plot(ang_c, v + v[:1], color=s["color"], linestyle=s["ls"], linewidth=1.3,
                marker=s["marker"], markersize=4.5, markeredgecolor=SURFACE, markeredgewidth=0.6)
    ax.set_xticks(ang); ax.set_xticklabels(RADAR_LABELS, fontsize=8.5, color=INK2)
    ax.set_ylim(0, 100); ax.set_yticks([25, 50, 75])
    ax.set_yticklabels(["25", "50", "75"], fontsize=6.5, color=MUTED)
    ax.set_rlabel_position(210)
    ax.grid(color=GRID, linewidth=0.6); ax.spines["polar"].set_color(AXIS)
    _tier_legend(ax, styles, names, loc="upper center", bbox_to_anchor=(0.5, -0.07), fontsize=7.5)
    ax.set_title("Client models on their own TEST split at round 100 — six metrics (%, outer ring = 100)",
                 loc="left", fontsize=10, pad=24)
    _save(fig, out_dir, "fig8_client_radar")


# ── F3: average client TEST, with the student's zero-shot TEST ────────────────

def test_average(tag, metric, out_dir):
    rows = _read(tag, "clients_test_rounds")
    per_round = defaultdict(list)
    for r in rows:
        per_round[int(r["round"])].append(float(r[metric]))
    rs = sorted(per_round)
    mean = np.array([np.mean(per_round[r]) for r in rs])
    sd   = np.array([np.std(per_round[r]) for r in rs])

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.fill_between(rs, mean - sd, mean + sd, color=SLOT[0], alpha=0.15, linewidth=0)
    ax.plot(rs, mean, color=SLOT[0], label="Clients, own TEST (mean ± 1 SD)")
    ends = [(rs[-1], mean[-1], f"{mean[-1]:.1f}")]

    try:
        g = defaultdict(list)
        for r in _read(tag, "generalization_test"):
            g[int(r["round"])].append(float(r[metric]))
        grs = [r for r in sorted(g) if r > 0]
        gm  = [np.mean(g[r]) for r in grs]
        ax.plot(grs, gm, color=SLOT[1], label="Student, held-out regions TEST (zero-shot)")
        ends.append((grs[-1], gm[-1], f"{gm[-1]:.1f}"))
    except FileNotFoundError:
        pass
    _end_labels(ax, ends)

    _mark_round(ax, _best_round(tag), "selected round (held-out VAL)")
    ax.set_xlabel("Communication round"); ax.set_ylabel(METRIC_LABEL[metric])
    ax.set_ylim(0, 100)
    ax.legend(loc="lower right")
    ax.set_title("Average test performance per round", loc="left", fontsize=10)
    _style(ax)
    _save(fig, out_dir, "fig3_test_average")


# ── F4: confidence per client ─────────────────────────────────────────────────

def confidence(tag, out_dir, names, rnd=None):
    rows = _read(tag, "clients_test_rounds")
    rnd = rnd or max(int(r["round"]) for r in rows)
    sel = sorted((r for r in rows if int(r["round"]) == rnd), key=lambda r: int(r["cid"]))
    cids = [int(r["cid"]) for r in sel]
    land = [float(r["conf_landslide"]) if r["conf_landslide"] not in ("", "nan") else np.nan for r in sel]
    over = [float(r["conf_mean"]) for r in sel]

    x = np.arange(len(cids)); w = 0.38
    fig, ax = plt.subplots(figsize=(9, 4.4))
    fig.subplots_adjust(top=0.78)
    ax.bar(x - w / 2 - 0.01, land, width=w, color=SLOT[0],
           label="Mean p(landslide) on pixels predicted landslide")
    ax.bar(x + w / 2 + 0.01, over, width=w, color=SLOT[1],
           label="Mean max-class probability, all pixels")
    ax.set_xticks(x)
    ax.set_xticklabels([_short(names.get(c, f"client {c}")) for c in cids], rotation=35, ha="right")
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Confidence (own TEST split)")
    fig.suptitle(f"Prediction confidence per client — round {rnd}", color=INK,
                 fontsize=10, x=0.01, y=0.98, ha="left")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.03), ncol=2, borderaxespad=0)
    _style(ax)
    _save(fig, out_dir, "fig4_confidence")


# ── F5 / F6: consensus (teacher) vs student on the proxy masks ────────────────

def _quality(tag):
    q = defaultdict(lambda: ([], []))
    for r in _read(tag, "proxy_quality"):
        rs, vs = q[(r["model"], r["source"])]
        rs.append(int(r["round"])); vs.append(float(r["iou"]))
    return q


def proxy_quality(tag, out_dir):
    q = _quality(tag)
    fig, ax = plt.subplots(figsize=(7, 4))
    ends = []
    for i, (model, label) in enumerate((("consensus", "Consensus (teacher)"),
                                        ("student", "Global student"))):
        rs, vs = q[(model, "ALL")]
        ax.plot(rs, vs, color=SLOT[i], label=label)
        ends.append((rs[-1], vs[-1], f"{vs[-1]:.1f}"))
    _end_labels(ax, ends)
    _mark_round(ax, _best_round(tag), "selected round")
    ax.set_xlabel("Communication round"); ax.set_ylabel("IoU vs real proxy masks (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="lower right")
    ax.set_title("Teacher vs student on the 880 proxy images", loc="left", fontsize=10)
    _style(ax)
    _save(fig, out_dir, "fig5_proxy_quality")


def proxy_quality_domains(tag, out_dir):
    q = _quality(tag)
    sources = sorted({s for (_, s) in q if s != "ALL"})
    fig, axes = plt.subplots(3, 4, figsize=(10.5, 7.2), sharex=True, sharey=True)
    for ax, src in zip(axes.flat, sources):
        for i, model in enumerate(("consensus", "student")):
            rs, vs = q[(model, src)]
            ax.plot(rs, vs, color=SLOT[i])
        ax.set_title(_short(src), loc="left")
        ax.set_ylim(0, 100)
        _style(ax)
    for ax in axes.flat[len(sources):]:
        ax.set_visible(False)
    handles = [plt.Line2D([], [], color=SLOT[0]), plt.Line2D([], [], color=SLOT[1])]
    fig.legend(handles, ["Consensus (teacher)", "Global student"], loc="upper right", ncol=2)
    fig.supxlabel("Communication round", color=INK2, fontsize=9)
    fig.supylabel("IoU vs real proxy masks (%)", color=INK2, fontsize=9)
    fig.suptitle("Teacher vs student per source domain", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, out_dir, "fig6_proxy_quality_domains")


# ── F7: expert matrix ─────────────────────────────────────────────────────────

def expert_matrix(tag, out_dir, names):
    rows = _read(tag, "proxy_expert")
    last = max(int(r["round"]) for r in rows)
    best = _best_round(tag)
    rounds = [r for r in dict.fromkeys([1, best, last]) if r > 0]
    cids = sorted({int(r["cid"]) for r in rows})
    idx = {c: i for i, c in enumerate(cids)}

    mats = {}
    for rnd in rounds:
        m = np.full((len(cids), len(cids)), np.nan)
        for r in rows:
            if int(r["round"]) == rnd:
                m[idx[int(r["cid"])], idx[int(r["source_cid"])]] = float(r["iou"])
        mats[rnd] = m
    vmax = max(np.nanmax(m) for m in mats.values())
    cmap = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
    labels = [_short(names.get(c, str(c))) for c in cids]

    fig, axes = plt.subplots(1, len(rounds), figsize=(5.2 * len(rounds), 5.2), squeeze=False)
    for ax, rnd in zip(axes[0], rounds):
        im = ax.imshow(mats[rnd], cmap=cmap, vmin=0, vmax=vmax)
        tag_txt = {1: "round 1", best: f"round {rnd} (selected)", last: f"round {rnd} (final)"}
        ax.set_title(tag_txt.get(rnd, f"round {rnd}"), loc="left")
        ax.set_xticks(range(len(cids))); ax.set_yticks(range(len(cids)))
        ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=7)
        ax.set_yticklabels(labels if ax is axes[0][0] else [], fontsize=7)
        for i in range(len(cids)):
            v = mats[rnd][i, i]
            if not np.isnan(v):
                ax.text(i, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                        color="#ffffff" if v > 0.55 * vmax else INK)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0][0].set_ylabel("Client model")
    for ax in axes[0]:
        ax.set_xlabel("Source domain of the proxy images")
    cb = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.025, pad=0.02)
    cb.set_label("IoU vs real proxy masks (%)", color=INK2)
    cb.outline.set_visible(False)
    fig.suptitle("Expert matrix — each client on each domain's proxy images (diagonal = own domain)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    _save(fig, out_dir, "fig7_expert_matrix")


# ── F8: radar ("hexagon") grid, 6 metrics per client ──────────────────────────

RADAR_KEYS = ["iou", "f1", "miou", "oa", "precision", "recall"]
RADAR_LABELS = ["IoU", "F1", "mIoU", "OA", "Precision", "Recall"]


def client_radar(tag, out_dir, names):
    pbest = {}
    for r in _read(tag, "clients_personal_best"):
        pbest[int(r["cid"])] = r
    final = {int(r["cid"]): r for r in _read(tag, "clients_final")}
    cids = sorted(pbest)
    ang = np.linspace(0, 2 * np.pi, len(RADAR_KEYS), endpoint=False)
    ang_c = np.concatenate([ang, ang[:1]])

    fig, axes = plt.subplots(3, 4, figsize=(11, 8.6), subplot_kw={"projection": "polar"})
    series = (("Own best round (chosen on own VAL)", pbest, SLOT[0]),
              ("Round 100", final, SLOT[1]))
    for ax, cid in zip(axes.flat, cids):
        for _, src, col in series:
            if cid not in src:
                continue
            v = [float(src[cid][f"test_{k}"]) for k in RADAR_KEYS]
            v = v + v[:1]
            ax.plot(ang_c, v, color=col, linewidth=1.4)
            ax.fill(ang_c, v, color=col, alpha=0.10)
        ax.set_xticks(ang); ax.set_xticklabels(RADAR_LABELS, fontsize=7, color=INK2)
        ax.set_ylim(0, 100); ax.set_yticks([25, 50, 75]); ax.set_yticklabels([])
        ax.grid(color=GRID, linewidth=0.6)
        ax.spines["polar"].set_color(AXIS)
        ax.set_title(f"{cid} · {_short(names.get(cid, f'client {cid}'))}", fontsize=8.5, pad=12)
    for ax in axes.flat[len(cids):]:
        ax.set_visible(False)
    handles = [plt.Line2D([], [], color=c) for _, _, c in series]
    fig.legend(handles, [s[0] for s in series], loc="upper right", ncol=2)
    fig.suptitle("Client models on their own TEST split — six metrics (rings at 25/50/75%)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, out_dir, "fig8_client_radar_panels")


# ── F9: client Dice losses per round ──────────────────────────────────────────

def client_losses(tag, out_dir, names):
    tr = defaultdict(lambda: {"r": [], "train": [], "dr": [], "digest": []})
    for r in _read(tag, "clients_train"):
        d = tr[int(r["cid"])]
        d["r"].append(int(r["round"])); d["train"].append(float(r["train_loss"]))
        if r["digest_loss"] not in ("", "nan"):
            d["dr"].append(int(r["round"])); d["digest"].append(float(r["digest_loss"]))
    val = defaultdict(lambda: ([], []))
    for r in _read(tag, "clients"):
        rs, vs = val[int(r["cid"])]
        rs.append(int(r["round"])); vs.append(float(r["loss"]))

    cids = sorted(tr)
    fig, axes = plt.subplots(3, 4, figsize=(10.5, 7.2), sharex=True, sharey=True)
    for ax, cid in zip(axes.flat, cids):
        d = tr[cid]
        ax.plot(d["r"], d["train"], color=SLOT[0])
        ax.plot(d["dr"], d["digest"], color=SLOT[1])
        if cid in val:
            ax.plot(*val[cid], color=SLOT[2])
        ax.set_title(f"{cid} · {_short(names.get(cid, f'client {cid}'))}", loc="left")
        ax.set_ylim(0, 1)
        _style(ax)
    for ax in axes.flat[len(cids):]:
        ax.set_visible(False)
    handles = [plt.Line2D([], [], color=c) for c in SLOT]
    fig.legend(handles, ["Revisit (train, real masks)", "Digest (soft Dice vs consensus)",
                         "Validation (real masks)"], loc="upper right", ncol=3)
    fig.supxlabel("Communication round", color=INK2, fontsize=9)
    fig.supylabel("Dice loss", color=INK2, fontsize=9)
    fig.suptitle("Client losses per round", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, out_dir, "fig9_client_losses_panels")


# ── F10: student distillation loss ────────────────────────────────────────────

def student_loss(tag, out_dir):
    rows = _read(tag, "rounds")
    rs = [int(r["round"]) for r in rows]
    vs = [float(r["student_distill_loss"]) for r in rows]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(rs, vs, color=SLOT[0])
    _end_label(ax, rs[-1], vs[-1], f"{vs[-1]:.3f}")
    _mark_round(ax, _best_round(tag), "selected round")
    ax.set_xlabel("Communication round"); ax.set_ylabel("Soft-Dice distillation loss")
    ax.set_ylim(0, max(vs) * 1.1)
    ax.set_title("Global student — distillation loss per round", loc="left", fontsize=10)
    _style(ax)
    _save(fig, out_dir, "fig10_student_distill_loss")


# ── F11 / F12: student on the held-out regions ────────────────────────────────

def _gen(tag, split, metric):
    per = defaultdict(dict)
    for r in _read(tag, f"generalization_{split}"):
        per[int(r["round"])][r["subdataset"]] = float(r[metric])
    return per


def student_heldout(tag, metric, out_dir):
    fig, ax = plt.subplots(figsize=(7, 4))
    ends = []
    for i, (split, label) in enumerate((("val", "Held-out VAL (selects the round)"),
                                        ("test", "Held-out TEST (reported)"))):
        per = _gen(tag, split, metric)
        rs = [r for r in sorted(per) if r > 0]
        vs = [np.mean(list(per[r].values())) for r in rs]
        ax.plot(rs, vs, color=SLOT[i], label=label)
        ends.append((rs[-1], vs[-1], f"{vs[-1]:.1f}"))
    _end_labels(ax, ends)
    _mark_round(ax, _best_round(tag), "selected round")
    ax.set_xlabel("Communication round"); ax.set_ylabel(f"Zero-shot {METRIC_LABEL[metric]}")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right")
    ax.set_title("Global student on the 5 unseen regions (mean)", loc="left", fontsize=10)
    _style(ax)
    _save(fig, out_dir, "fig11_student_heldout")


def heldout_regions(tag, metric, out_dir):
    per = _gen(tag, "test", metric)
    rs = [r for r in sorted(per) if r > 0]
    regions = list(per[rs[0]].keys())
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for i, reg in enumerate(regions):
        ax.plot(rs, [per[r].get(reg, np.nan) for r in rs], color=SLOT5[i % len(SLOT5)],
                label=_short(reg))
    _mark_round(ax, _best_round(tag), "selected round")
    ax.set_xlabel("Communication round"); ax.set_ylabel(f"Zero-shot {METRIC_LABEL[metric]} (TEST)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right", ncol=2)
    ax.set_title("Global student per unseen region", loc="left", fontsize=10)
    _style(ax)
    _save(fig, out_dir, "fig12_heldout_regions")


# ── F13: few-shot adaptation ──────────────────────────────────────────────────

def adaptation(tag, out_dir, metric="iou"):
    rows = _read(tag, "domain_adapt_individual")
    stu = {r["subdataset"]: r for r in rows if r["init"] == "student"}
    ctl = {r["subdataset"]: r for r in rows if r["init"] == "imagenet"}
    regs = list(stu)
    series = [("Zero-shot (student)", [float(stu[g][f"zs_test_{metric}"]) for g in regs]),
              ("Few-shot, student init", [float(stu[g][f"ft_test_{metric}"]) for g in regs]),
              ("Few-shot, ImageNet init (no FL)",
               [float(ctl[g][f"ft_test_{metric}"]) if g in ctl else np.nan for g in regs])]
    x = np.arange(len(regs)); w = 0.26
    fig, ax = plt.subplots(figsize=(8, 4.4))
    fig.subplots_adjust(top=0.80)
    for i, (label, vals) in enumerate(series):
        ax.bar(x + (i - 1) * (w + 0.015), vals, width=w, color=SLOT[i], label=label)
    ax.set_xticks(x); ax.set_xticklabels([_short(g) for g in regs])
    ax.set_ylim(0, 100); ax.set_ylabel(f"{METRIC_LABEL[metric]} on held-out TEST (30%)")
    fig.suptitle("Few-shot adaptation on each unseen region (trained on its ADAPT 50%)",
                 color=INK, fontsize=10, x=0.01, y=0.98, ha="left")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.03), ncol=3, borderaxespad=0)
    _style(ax)
    _save(fig, out_dir, "fig13_adaptation")


# ── F14: student vs its teachers ──────────────────────────────────────────────

def student_vs_teachers(tag, out_dir, names, metric="iou"):
    rows = _read(tag, "clients_test")
    best = _best_round(tag)
    rnd = best if any(int(r["round"]) == best for r in rows) else max(int(r["round"]) for r in rows)
    sel = sorted((r for r in rows if int(r["round"]) == rnd), key=lambda r: int(r["cid"]))
    cids = [int(r["cid"]) for r in sel]
    x = np.arange(len(cids)); w = 0.38
    fig, ax = plt.subplots(figsize=(9, 4.4))
    fig.subplots_adjust(top=0.80)
    ax.bar(x - w / 2 - 0.01, [float(r[metric]) for r in sel], width=w, color=SLOT[0],
           label="Client's own model (teacher)")
    ax.bar(x + w / 2 + 0.01, [float(r[f"student_{metric}"]) for r in sel], width=w,
           color=SLOT[1], label="Global student")
    ax.set_xticks(x)
    ax.set_xticklabels([_short(names.get(c, f"client {c}")) for c in cids], rotation=35, ha="right")
    ax.set_ylim(0, 100); ax.set_ylabel(f"{METRIC_LABEL[metric]} on client TEST")
    fig.suptitle(f"Student vs its teachers on each client's test data — round {rnd}",
                 color=INK, fontsize=10, x=0.01, y=0.98, ha="left")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.03), ncol=2, borderaxespad=0)
    _style(ax)
    _save(fig, out_dir, "fig14_student_vs_teachers")


# ── F16: communication cost per client per round ──────────────────────────────

def communication(out_dir):
    n_pix = config.PROXY_POOL_SIZE_PER_CLIENT * config.NUM_CLIENTS * config.IMAGE_SIZE ** 2
    mib = 1024 ** 2
    preds = [("float32, both classes (current)", n_pix * 2 * 4),
             ("float32, landslide channel only", n_pix * 4),
             ("float16, landslide channel only", n_pix * 2),
             ("uint8, landslide channel only", n_pix * 1)]
    weights = [(f"{k} weights", v * 4) for k, v in PARAMS.items()]
    items = [(l, b / mib, SLOT[0]) for l, b in preds] + [(l, b / mib, SLOT[1]) for l, b in weights]

    fig, ax = plt.subplots(figsize=(8, 4.6))
    fig.subplots_adjust(top=0.78)
    y = np.arange(len(items))[::-1]
    ax.barh(y, [v for _, v, _ in items], color=[c for _, _, c in items], height=0.62)
    for yi, (_, v, _) in zip(y, items):
        ax.text(v * 1.08, yi, f"{v:,.0f} MiB", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(y); ax.set_yticklabels([l for l, _, _ in items], fontsize=8)
    ax.set_xscale("log"); ax.set_xlim(10, 10_000)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("MiB per client per round (log scale)")
    fig.suptitle("Communication cost per client per round", color=INK, fontsize=10,
                 x=0.01, y=0.98, ha="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=SLOT[0]), plt.Rectangle((0, 0), 1, 1, color=SLOT[1])]
    ax.legend(handles, [f"FedMD+S: predictions on {config.PROXY_POOL_SIZE_PER_CLIENT * config.NUM_CLIENTS} "
                        f"proxy images (same size again for the consensus download)",
                        "Weight exchange (FedAvg-style), for comparison"],
              loc="lower left", bbox_to_anchor=(0, 1.02), borderaxespad=0, fontsize=7.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    _save(fig, out_dir, "fig16_communication")


# ══ F17–F27: method, mechanism and ablation figures ══════════════════════════

# Sensor and ground resolution (m) per subdataset, from Table 2 of the CAS Landslide Dataset paper.
CAS_SENSOR = {
    "palu": ("SAT", 5.0), "Lombok": ("SAT", 5.0), "Hokkaido Iburi-Tobu": ("SAT", 3.0),
    "Tiburon Peninsula（Sentinel）": ("SAT", 5.0), "Tiburon Peninsula（planet）": ("SAT", 4.0),
    "Mengdong Township": ("SAT", 0.5), "Moxitaidi (SAT)": ("SAT", 0.6),
    "Moxitaidi (UAV-0.6m)": ("UAV", 0.6), "Moxitaidi (UAV-1m)": ("UAV", 1.0),
    "Moxi town（UAV-0.2m）": ("UAV", 0.2), "Moxi town（UAV-1m）": ("UAV", 1.0),
    "Longxi River(SAT)": ("SAT", 0.5), "Longxi River（UAV）": ("UAV", 0.5),
    "Jiuzhai valley (UAV-0.2m)": ("UAV", 0.2), "Jiuzhai valley (UAV-0.5m)": ("UAV", 0.5),
    "Wenchuan": ("SAT", 5.0),
}
SENSOR_COLOR = {"UAV": SLOT[0], "SAT": SLOT[1]}


def _sensor(name):
    return CAS_SENSOR.get(name, ("SAT", np.nan))


def _scatter(ax, x, y, color, marker="o", hollow=False, size=42, label=None, z=3):
    """Dots with a 2px surface ring; hollow = outline only (a second series)."""
    ax.scatter(x, y, s=size, marker=marker, zorder=z, label=label,
               facecolors="none" if hollow else color, edgecolors=color if hollow else SURFACE,
               linewidths=1.3 if hollow else 0.8)


def _point_labels(ax, xs, ys, texts, dx=1.2, dy=0.0, ha="left", gap=0.0, xtol=0.0,
                  mult=None, logx=False):
    """Direct labels beside points."""
    xs, ys = list(xs), list(ys)
    placed, pos = [], {}
    for i in np.argsort(ys):
        xn = np.log10(xs[i]) if logx else xs[i]
        ty = ys[i] + dy
        if gap > 0:
            for px, py in sorted(placed, key=lambda p: p[1]):
                if abs(xn - px) < xtol and py - gap < ty < py + gap:
                    ty = py + gap
        placed.append((xn, ty)); pos[i] = ty
    for i, t in enumerate(texts):
        xt = xs[i] * mult if mult else xs[i] + dx
        lead = abs(pos[i] - ys[i] - dy) > 1e-9
        ax.annotate(t, (xs[i], ys[i]), xytext=(xt, pos[i]), fontsize=6.5, color=INK2, va="center", ha=ha,
                    arrowprops=dict(arrowstyle="-", color=AXIS, linewidth=0.5, shrinkA=1, shrinkB=3)
                    if lead else None)


def _final_round(rows):
    return max(int(r["round"]) for r in rows)


# ── F17: method overview ──────────────────────────────────────────────────────

def method_overview(out_dir):
    """Method overview: clients, proxy pool, owner-weighted consensus and student."""
    from matplotlib.patches import FancyBboxPatch
    w_txt = "equal" if config.OWNER_WEIGHT is None else f"{config.OWNER_WEIGHT:g}"
    fig = plt.figure(figsize=(10, 6.0))
    ax = fig.add_axes([0.005, 0.0, 0.99, 0.93])
    ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")

    def box(x0, y0, w, h, title, lines, fc="#f3f2ee", fs=7.4):
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    facecolor=fc, edgecolor=AXIS, linewidth=0.9, zorder=1))
        ax.text(x0 + 1.2, y0 + h - 1.6, title, fontsize=8.6, fontweight="bold", color=INK,
                va="top", zorder=2)
        for i, line in enumerate(lines):
            ax.text(x0 + 1.2, y0 + h - 5.0 - i * 2.75, line, fontsize=fs, color=INK2,
                    va="top", zorder=2)

    client_lines = ["own model (any architecture)", "private data: train / val / test",
                    "[1] digest: soft Dice to consensus", "[2] revisit: Dice on own masks"]
    centres = []
    for x0, title in ((1, "Client 1"), (27, "Client 2"), (56, "Client K")):
        box(x0, 43, 23.5, 16, title, client_lines)
        centres.append(x0 + 11.75)
    ax.text(53.2, 51, "···", fontsize=16, color=INK2, ha="center", va="center")
    box(82, 43, 17, 16, "Proxy pool", ["880 images", "80 from each client", "every client predicts",
                                        "on all of them"], fc="#eef4fc", fs=7.0)

    box(1, 3, 75, 28, "Server", [])
    ax.text(2.2, 25.6, "[4] owner-weighted consensus, per proxy image owned by client o:", fontsize=7.6,
            color=INK2, va="top")
    ax.text(4.0, 21.2, r"$C(x) = w\,p_o(x) + \frac{1-w}{K-1}\sum_{k \neq o} p_k(x)$", fontsize=9.6,
            color=INK, va="top")
    ax.text(2.2, 14.6, "[5] global student (DeepLabV3+ / ResNet-50), distilled each round:", fontsize=7.6,
            color=INK2, va="top")
    ax.text(4.0, 10.4, r"$\mathcal{L} = \alpha\,\mathcal{L}_{Dice}(p, \mathrm{mask}) + (1-\alpha)\,\mathcal{L}_{KD}(p, C)$",
            fontsize=9.6, color=INK, va="top")
    ax.text(2.2, 5.4, f"w = {w_txt},  α = {config.STUDENT_HARD_ALPHA:g},  K = {config.NUM_CLIENTS}; "
            "the student never sends anything back", fontsize=7.2, color=MUTED, va="top")

    box(79, 3, 20, 28, "Evaluation of the student",
        ["5 unseen regions:", "  VAL 20% → picks the round", "  TEST 30% → zero-shot",
         "  ADAPT 50% → few-shot", "11 training regions:", "  server-test 10% → in-domain"],
        fc="#eef8f3", fs=7.0)

    arrow = dict(arrowstyle="-|>", lw=1.4, shrinkA=0, shrinkB=0, mutation_scale=10)
    for cx in centres:
        ax.annotate("", xy=(cx - 4, 31.6), xytext=(cx - 4, 42.6), arrowprops={**arrow, "color": SLOT[0]})
        ax.annotate("", xy=(cx + 4, 42.6), xytext=(cx + 4, 31.6), arrowprops={**arrow, "color": SLOT[1]})
    ax.text(78, 39.2, "▼ [3] softmax on the proxy pool", fontsize=7.2, color=SLOT[0], va="center")
    ax.text(78, 35.2, "▲ consensus C, for next round's [1]", fontsize=7.2, color=SLOT[1], va="center")
    ax.annotate("", xy=(78.6, 17), xytext=(76.4, 17), arrowprops={**arrow, "color": INK})
    fig.suptitle("FedMD+S — FedMD with a server-side distilled student", color=INK, fontsize=11,
                 x=0.01, y=0.98, ha="left")
    _save(fig, out_dir, "fig17_method_overview")


# ── F18: vote dilution ────────────────────────────────────────────────────────

def vote_dilution(tag, out_dir, names, rnd=None):
    q = {(int(r["round"]), r["model"], r["source"]): float(r["iou"]) for r in _read(tag, "proxy_quality")}
    g_rows = _read(tag, "student_on_client_global")
    g = {(int(r["round"]), int(r["cid"])): float(r["iou"]) for r in g_rows}
    E = {(int(r["round"]), int(r["cid"]), int(r["source_cid"])): float(r["iou"])
         for r in _read(tag, "proxy_expert")}
    rnd = rnd or _final_round(g_rows)
    cids = sorted(names)
    cons = np.array([q[(rnd, "consensus", names[c])] for c in cids])
    stu = np.array([g[(rnd, c)] for c in cids])
    others = np.array([np.mean([E[(rnd, k, c)] for k in cids if k != c]) for c in cids])
    expert = np.array([E[(rnd, c, c)] for c in cids])
    cols = [SENSOR_COLOR[_sensor(names[c])[0]] for c in cids]
    labels = [_short(names[c]) for c in cids]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.6))
    for ax in (a1, a2):
        ax.plot([0, 100], [0, 100], color=GRID, linewidth=0.9, zorder=1)
        ax.set_xlim(0, 100); ax.set_ylim(0, 100); _style(ax)
    for x, y, c in zip(cons, stu, cols):
        _scatter(a1, x, y, c)
    _point_labels(a1, cons, stu, labels, gap=3.2, xtol=14)
    r1 = np.corrcoef(cons, stu)[0, 1]
    a1.set_xlabel("Consensus vs real proxy masks, IoU (%)"); a1.set_ylabel("Student on server-test, IoU (%)")
    a1.set_title(f"(a) The student follows the consensus  (r = {r1:.2f})", loc="left", fontsize=9.5)

    for i in range(len(cids)):
        a2.plot([others[i], expert[i]], [cons[i], cons[i]], color=GRID, linewidth=0.9, zorder=1)
        _scatter(a2, others[i], cons[i], cols[i])
        _scatter(a2, expert[i], cons[i], cols[i], marker="D", hollow=True, size=30)
    _point_labels(a2, others, cons, labels, dx=-1.2, ha="right", gap=3.2, xtol=14)
    r2 = np.corrcoef(others, cons)[0, 1]
    r3 = np.corrcoef(expert, cons)[0, 1]
    a2.set_xlabel("Score on that region's proxy images, IoU (%)"); a2.set_ylabel("Consensus, IoU (%)")
    a2.set_title(f"(b) The consensus follows the other 10 clients  (r = {r2:.2f}; owner r = {r3:.2f})",
                 loc="left", fontsize=9.5)
    handles = [plt.Line2D([], [], linestyle="none", marker="o", color=SENSOR_COLOR["UAV"], label="UAV region"),
               plt.Line2D([], [], linestyle="none", marker="o", color=SENSOR_COLOR["SAT"], label="satellite region"),
               plt.Line2D([], [], linestyle="none", marker="o", color=INK2, label="other 10 clients (mean)"),
               plt.Line2D([], [], linestyle="none", marker="D", markerfacecolor="none", color=INK2,
                          label="the region's own client")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04), fontsize=8)
    fig.suptitle(f"Vote dilution, round {rnd}: one expert against ten non-experts per proxy image",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    _save(fig, out_dir, "fig18_vote_dilution")


# ── F19 / F20: owner-weighted consensus — the w study (evaluate_owner_weight.py)

def _owner_tag(tag, given=None):
    import re
    for t in [given, tag, re.sub(r"_w[0-9.]+$", "", tag)]:
        if t and os.path.exists(os.path.join(config.RESULTS_DIR, f"{t}_owner_weight_grid.csv")):
            return t
    raise FileNotFoundError(f"{tag}_owner_weight_grid.csv — run owner_weight_job.sh first")


def _w_tick(w):
    return "1/11" if abs(w - 1 / 11) < 1e-3 else f"{w:g}"


def owner_weight_study(tag, out_dir, owner_tag=None):
    ot = _owner_tag(tag, owner_tag)
    cons = [r for r in _read(ot, "owner_weight_consensus") if r["scope"] == "REGION_MEAN"]
    grid = _read(ot, "owner_weight_grid")
    chosen = config.OWNER_WEIGHT

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.3))
    rounds = sorted({r["round"] for r in cons}, key=lambda s: int(s) if s.isdigit() else 10 ** 6)
    for i, rnd in enumerate(rounds):
        rs = sorted((float(r["w"]), float(r["iou"])) for r in cons if r["round"] == rnd)
        a1.plot([w for w, _ in rs], [v for _, v in rs], color=SLOT[i % 3], marker="o", markersize=5,
                markeredgecolor=SURFACE, label=f"clients of round {rnd}")
    a1.set_ylabel("Consensus vs real proxy masks, IoU (%)\n(mean over the 11 regions)")
    a1.set_title("(a) Label quality of the consensus", loc="left", fontsize=9.5)

    pts = sorted((float(r["w"]), r) for r in grid if r["w"] != "untouched")
    ws = [w for w, _ in pts]
    for i, (key, label) in enumerate((("val_iou", "held-out VAL (picks)"), ("test_iou", "held-out TEST"),
                                      ("server_test_iou", "clients' server-test"))):
        a2.plot(ws, [float(r[key]) for _, r in pts], color=SLOT[i], marker="o", markersize=5,
                markeredgecolor=SURFACE, label=label)
    a2.set_ylabel("Student IoU (%) after 3 epochs with that consensus")
    a2.set_title("(b) The student fine-tuned on it", loc="left", fontsize=9.5)
    for ax in (a1, a2):
        ax.set_xlabel("Owner weight w  (1/11 = equal weights)")
        ax.set_xticks(ws); ax.set_xticklabels([_w_tick(w) for w in ws], fontsize=7.5)
        ax.set_ylim(0, 100)
        if chosen is not None:
            ax.axvline(chosen, color=MUTED, linewidth=0.8)
            ax.annotate(f"chosen w = {chosen:g}", (chosen, 1.0), xycoords=("data", "axes fraction"),
                        xytext=(3, -3), textcoords="offset points", va="top", fontsize=7, color=INK2)
        ax.legend(loc="lower right", fontsize=7.5)
        _style(ax)
    fig.suptitle("Owner-weighted consensus: the proxy image's own client gets weight w",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, out_dir, "fig19_owner_weight_study")


def owner_weight_regions(tag, out_dir, owner_tag=None):
    ot = _owner_tag(tag, owner_tag)
    rows = _read(ot, "owner_weight_consensus")
    rnd = sorted({r["round"] for r in rows}, key=lambda s: int(s) if s.isdigit() else 10 ** 6)[0]
    ws = sorted({float(r["w"]) for r in rows})
    w_eq = min(ws)
    target = config.OWNER_WEIGHT if config.OWNER_WEIGHT is not None else 0.7
    w_ch = min(ws, key=lambda w: abs(w - target))
    per = defaultdict(dict)
    for r in rows:
        if r["round"] == rnd and r["scope"] not in ("ALL", "REGION_MEAN"):
            per[r["scope"]][float(r["w"])] = float(r["iou"])
    regs = sorted(per, key=lambda s: per[s][w_eq])
    x = np.arange(len(regs)); bw = 0.38
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    fig.subplots_adjust(top=0.80)
    ax.bar(x - bw / 2 - 0.01, [per[s][w_eq] for s in regs], width=bw, color=SLOT[0],
           label=f"equal weights (w = {_w_tick(w_eq)})")
    ax.bar(x + bw / 2 + 0.01, [per[s][w_ch] for s in regs], width=bw, color=SLOT[1],
           label=f"owner-weighted (w = {w_ch:g})")
    ax.set_xticks(x); ax.set_xticklabels([_short(s) for s in regs], rotation=35, ha="right")
    ax.set_ylim(0, 100); ax.set_ylabel("Consensus vs real proxy masks, IoU (%)")
    fig.suptitle(f"Consensus quality per training region, round-{rnd} clients", color=INK,
                 fontsize=10, x=0.01, y=0.98, ha="left")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.03), ncol=2, borderaxespad=0)
    _style(ax)
    _save(fig, out_dir, "fig20_owner_weight_regions")


# ── F21: ablation across full runs ────────────────────────────────────────────

def _run_label(t):
    import re
    m = re.search(r"_a([0-9.]+)", t)
    a = float(m.group(1)) if m else 0.0
    mw = re.search(r"_w([0-9.]+)", t)
    return ", ".join([f"α {a:g}" if a else "label-free",
                      "shuffled" if "_shuf" in t else "fixed order",
                      f"w {float(mw.group(1)):g}" if mw else "equal weights"])


def _history(t):
    with open(os.path.join(config.RESULTS_DIR, f"{t}_history.json"), encoding="utf-8") as f:
        return json.load(f)


def ablation_runs(tags, out_dir, metric="iou"):
    runs = []
    for t in tags:
        try:
            per = _gen(t, "test", metric)
            best = int(_history(t).get("best_round", -1))
        except (FileNotFoundError, OSError):
            print(f"  F21: {t} not found — left out")
            continue
        rs = [r for r in sorted(per) if r > 0]
        mean = [np.mean(list(per[r].values())) for r in rs]
        zt = np.mean(list(per[best].values())) if best in per else np.nan
        try:
            ft = np.mean([float(r[f"ft_test_{metric}"]) for r in _read(t, "domain_adapt_individual")
                          if r["init"] == "student"])
        except FileNotFoundError:
            ft = np.nan
        try:
            st = np.mean([float(r[metric]) for r in _read(t, "student_on_client_global")
                          if int(r["round"]) == best])
        except FileNotFoundError:
            st = np.nan
        runs.append((t, rs, mean, best, zt, st, ft))
    if len(runs) < 2:
        raise FileNotFoundError("at least two runs' results (see --compare-tags)")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.35, 1]})
    for i, (t, rs, mean, best, *_rest) in enumerate(runs):
        c = SLOT[i % 3]
        a1.plot(rs, mean, color=c, linewidth=1.4, label=_run_label(t))
        if best in rs:
            a1.plot([best], [mean[rs.index(best)]], marker="o", markersize=6, color=c,
                    markeredgecolor=SURFACE, zorder=4)
    a1.set_xlabel("Communication round"); a1.set_ylabel(f"Zero-shot {METRIC_LABEL[metric]}, held-out TEST")
    a1.set_ylim(0, 100); a1.legend(loc="upper right", fontsize=7.5)
    a1.set_title("(a) Student on the 5 unseen regions per round (dot = selected round)", loc="left", fontsize=9.5)
    _style(a1)

    groups = ["zero-shot TEST", "server-test (in-domain)", "few-shot TEST"]
    x = np.arange(len(groups)); bw = 0.8 / len(runs)
    for i, (t, _, _, _, zt, st, ft) in enumerate(runs):
        vals = [zt, st, ft]
        pos = x - 0.4 + bw * (i + 0.5)
        a2.bar(pos, [0 if np.isnan(v) else v for v in vals], width=bw * 0.94, color=SLOT[i % 3])
        for p_, v in zip(pos, vals):
            a2.text(p_, (0 if np.isnan(v) else v) + 1.2, "n/a" if np.isnan(v) else f"{v:.1f}",
                    ha="center", fontsize=6.8, color=INK2)
    a2.set_xticks(x); a2.set_xticklabels(groups, fontsize=8)
    a2.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=SLOT[i % 3]) for i in range(len(runs))],
              labels=[_run_label(r[0]) for r in runs], loc="upper left", fontsize=7)
    a2.set_ylim(0, 100); a2.set_ylabel(f"{METRIC_LABEL[metric]} at the selected round")
    a2.set_title("(b) Reported numbers", loc="left", fontsize=9.5)
    _style(a2)
    fig.suptitle("Ablation across full runs", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, out_dir, "fig21_ablation_runs")


# ── F22: α sensitivity (evaluate_student_alpha.py) ────────────────────────────

def alpha_sensitivity(out_dir, alpha_tag="feddf_000_nodef"):
    try:
        rows, order = _read(alpha_tag, "alpha_grid_shuffled"), "shuffled"
    except FileNotFoundError:
        rows, order = _read(alpha_tag, "alpha_grid"), "fixed"
    pts = sorted((float(r["alpha"]), r) for r in rows if r["alpha"] != "untouched")
    al = [a for a, _ in pts]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ends = []
    for i, (key, label) in enumerate((("val_iou", "held-out VAL (picks α)"), ("test_iou", "held-out TEST"),
                                      ("client_test_iou", "clients' TEST (in-domain)"))):
        vs = [float(r[key]) for _, r in pts]
        ax.plot(al, vs, color=SLOT[i], marker="o", markersize=4, markeredgecolor=SURFACE, label=label)
        ends.append((al[-1], vs[-1], f"{vs[-1]:.1f}"))
    _end_labels(ax, ends)
    a = config.STUDENT_HARD_ALPHA
    ax.axvline(a, color=MUTED, linewidth=0.8)
    ax.annotate(f"chosen α = {a:g}", (a, 1.0), xycoords=("data", "axes fraction"), xytext=(3, -3),
                textcoords="offset points", va="top", fontsize=7, color=INK2)
    ax.set_xlabel("α — weight of the real-mask Dice term in the student's loss")
    ax.set_ylabel("Student IoU (%) after 3 epochs"); ax.set_ylim(0, 100); ax.set_xlim(-0.02, 1.08)
    ax.legend(loc="upper right", fontsize=7.5)
    ax.set_title(f"Sensitivity to α (proxy order {order})", loc="left", fontsize=10)
    _style(ax)
    _save(fig, out_dir, "fig22_alpha_sensitivity")


# ── F24: performance vs sensor and ground resolution ──────────────────────────

def resolution_scatter(tag, out_dir, names, metric="iou"):
    best = _best_round(tag)
    per = _gen(tag, "test", metric)
    rnd = best if best in per else max(per)
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    xs, ys, ts = [], [], []
    for reg, v in per[rnd].items():
        s, res = _sensor(reg)
        _scatter(ax, res, v, SENSOR_COLOR[s], marker="D", size=46)
        xs.append(res); ys.append(v); ts.append(_short(reg))
    try:
        g = {int(r["cid"]): float(r[metric]) for r in _read(tag, "student_on_client_global")
             if int(r["round"]) == rnd}
        for cid, v in g.items():
            s, res = _sensor(names.get(cid, ""))
            _scatter(ax, res, v, SENSOR_COLOR[s], hollow=True, size=40)
            xs.append(res); ys.append(v); ts.append(_short(names.get(cid, str(cid))))
    except FileNotFoundError:
        pass
    _point_labels(ax, xs, ys, ts, mult=1.07, gap=3.4, xtol=0.25, logx=True)
    ax.set_xscale("log"); ax.set_xlim(0.15, 9)
    ax.set_xticks([0.2, 0.5, 1, 2, 5]); ax.set_xticklabels(["0.2", "0.5", "1", "2", "5"])
    ax.set_ylim(0, 100); ax.set_xlabel("Ground resolution (m, CAS Table 2, log scale)")
    ax.set_ylabel(f"Student {METRIC_LABEL[metric]}")
    handles = [plt.Line2D([], [], linestyle="none", marker="o", color=SENSOR_COLOR["UAV"], label="UAV"),
               plt.Line2D([], [], linestyle="none", marker="o", color=SENSOR_COLOR["SAT"], label="satellite"),
               plt.Line2D([], [], linestyle="none", marker="D", color=INK2, label="unseen region, zero-shot TEST"),
               plt.Line2D([], [], linestyle="none", marker="o", markerfacecolor="none", color=INK2,
                          label="training region, server-test")]
    ax.legend(handles=handles, loc="upper right", fontsize=7.5)
    ax.set_title(f"Student vs sensor and resolution, round {rnd}", loc="left", fontsize=10)
    _style(ax)
    _save(fig, out_dir, "fig24_resolution")


# ── F25–F27: need the trained student, the data and (ideally) a GPU ───────────

def model_figures(tag, out_dir, n_feat=40):
    """Figures that run the trained student: feature map, reliability diagram, IoU by landslide size."""
    import torch
    import data_utils
    from model import build_model
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    path = os.path.join(config.CHECKPOINT_DIR, f"{tag}_best.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    student = build_model(config.GLOBAL_STUDENT_ARCHITECTURE, config.GLOBAL_STUDENT_ENCODER).to(device)
    student.load_state_dict(torch.load(path, map_location=device))
    student.eval()
    cds, _ = data_utils.build_client_datasets(preprocessed_dir=config.PREPROCESSED_DIR)
    hds = data_utils.build_heldout_datasets(preprocessed_dir=config.PREPROCESSED_DIR)
    sets = [("unseen", h["name"], h["test_dataset"]) for h in hds] + \
           [("server-test", c["subdataset"], c["global_ds"]) for c in cds if c.get("global_ds") is not None]
    groups = ("unseen", "server-test")

    nb = 10
    cal = {gname: {k: torch.zeros(nb, dtype=torch.float64) for k in ("n", "pos", "p")} for gname in groups}
    img = {gname: [] for gname in groups}
    feats, feat_meta = [], []
    rng = np.random.RandomState(config.SEED)
    with torch.no_grad():
        for gname, rname, ds in sets:
            pick = set(rng.permutation(len(ds))[:n_feat].tolist())
            idx = 0
            for images, masks in data_utils.get_dataloader(ds, shuffle=False):
                images, y = images.to(device), masks.to(device)
                p1 = torch.softmax(student(images), dim=1)[:, 1]
                b = torch.clamp((p1 * nb).long(), max=nb - 1).flatten()
                cal[gname]["n"] += torch.bincount(b, minlength=nb).double().cpu()
                cal[gname]["pos"] += torch.bincount(b, weights=y.flatten().double(), minlength=nb).cpu()
                cal[gname]["p"] += torch.bincount(b, weights=p1.flatten().double(), minlength=nb).cpu()
                pred, lab = p1 > 0.5, y.bool()
                frac = lab.float().mean((1, 2))
                tp = (pred & lab).sum((1, 2)); fp = (pred & ~lab).sum((1, 2)); fn = (~pred & lab).sum((1, 2))
                img[gname] += list(zip(frac.tolist(), tp.tolist(), fp.tolist(), fn.tolist()))
                sel = [j for j in range(len(images)) if idx + j in pick]
                if sel:
                    f = student.encoder(images[sel])[-1].mean((2, 3)).cpu().numpy()
                    feats.append(f)
                    feat_meta += [(gname, rname)] * len(sel)
                idx += len(images)

    # F26: reliability diagram
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.3))
    a1.plot([0, 1], [0, 1], color=GRID, linewidth=0.9)
    for i, gname in enumerate(groups):
        n = cal[gname]["n"].numpy(); ok = n > 0
        conf = cal[gname]["p"].numpy()[ok] / n[ok]; freq = cal[gname]["pos"].numpy()[ok] / n[ok]
        ece = float(np.sum(n[ok] / n.sum() * np.abs(freq - conf)))
        a1.plot(conf, freq, color=SLOT[i], marker="o", markersize=4.5, markeredgecolor=SURFACE,
                label=f"{gname}  (ECE {ece:.3f})")
        a2.bar(np.arange(nb) + (i - 0.5) * 0.4, n / n.sum(), width=0.38, color=SLOT[i], label=gname)
    a1.set_xlabel("Predicted landslide probability (bin mean)"); a1.set_ylabel("Observed landslide frequency")
    a1.set_xlim(0, 1); a1.set_ylim(0, 1); a1.legend(loc="upper left", fontsize=7.5)
    a1.set_title("(a) Reliability (diagonal = calibrated)", loc="left", fontsize=9.5)
    a2.set_yscale("log"); a2.set_xticks(range(nb)); a2.set_xticklabels([f"{k/nb:.1f}" for k in range(nb)], fontsize=7)
    a2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    a2.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a2.set_xlabel("Probability bin (lower edge)"); a2.set_ylabel("Share of pixels (log)")
    a2.legend(loc="upper center", fontsize=7.5)
    a2.set_title("(b) How often each probability occurs", loc="left", fontsize=9.5)
    for ax in (a1, a2):
        _style(ax)
    fig.suptitle("Calibration of the selected-round student", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, out_dir, "fig26_reliability")

    # F27: IoU by landslide size (pooled per bin; images without landslide left out)
    edges = [0, 0.01, 0.05, 0.10, 0.20, 0.40, 1.0001]
    blabels = ["<1%", "1–5%", "5–10%", "10–20%", "20–40%", ">40%"]
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    fig.subplots_adjust(top=0.80)
    x = np.arange(len(blabels))
    for i, gname in enumerate(groups):
        arr = np.array([t for t in img[gname] if t[0] > 0], dtype=float).reshape(-1, 4)
        vals, ns = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = arr[(arr[:, 0] > lo if lo == 0 else arr[:, 0] >= lo) & (arr[:, 0] < hi)]
            den = s[:, 1].sum() + s[:, 2].sum() + s[:, 3].sum()
            vals.append(100 * s[:, 1].sum() / den if den else np.nan); ns.append(len(s))
        pos = x + (i - 0.5) * 0.4
        ax.bar(pos, np.nan_to_num(vals), width=0.38, color=SLOT[i], label=gname)
        for p_, v, n_ in zip(pos, vals, ns):
            ax.text(p_, (0 if np.isnan(v) else v) + 1.2, f"n={n_}", ha="center", fontsize=6.3, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels(blabels)
    ax.set_xlabel("Landslide share of the image (ground truth)"); ax.set_ylabel("Pooled landslide IoU (%)")
    ax.set_ylim(0, 100)
    fig.suptitle("Student IoU by landslide size (images without landslide left out)", color=INK,
                 fontsize=10, x=0.01, y=0.98, ha="left")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.03), ncol=2, borderaxespad=0)
    _style(ax)
    _save(fig, out_dir, "fig27_iou_by_size")

    # F25: feature map — PCA (NumPy SVD) of the encoder's deepest features
    X = np.concatenate(feats, axis=0)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    _, S, Vt = np.linalg.svd(X, full_matrices=False)
    Z = X @ Vt[:2].T
    var = S ** 2 / np.sum(S ** 2)
    fig, ax = plt.subplots(figsize=(8.6, 6.0))
    regions = list(dict.fromkeys(r for _, r in feat_meta))
    cxs, cys = [], []
    for reg in regions:
        sel = np.array([r == reg for _, r in feat_meta])
        gname = feat_meta[int(np.argmax(sel))][0]
        c = SENSOR_COLOR[_sensor(reg)[0]]
        _scatter(ax, Z[sel, 0], Z[sel, 1], c, marker="D" if gname == "unseen" else "o",
                 hollow=gname == "unseen", size=14, z=2)
        cxs.append(Z[sel, 0].mean()); cys.append(Z[sel, 1].mean())
    _point_labels(ax, cxs, cys, [_short(r) for r in regions], dx=0.0, ha="center",
                  gap=0.045 * np.ptp(Z[:, 1]), xtol=0.14 * np.ptp(Z[:, 0]))
    handles = [plt.Line2D([], [], linestyle="none", marker="o", color=SENSOR_COLOR["UAV"], label="UAV"),
               plt.Line2D([], [], linestyle="none", marker="o", color=SENSOR_COLOR["SAT"], label="satellite"),
               plt.Line2D([], [], linestyle="none", marker="o", color=INK2, label="training region"),
               plt.Line2D([], [], linestyle="none", marker="D", markerfacecolor="none", color=INK2,
                          label="unseen region")]
    ax.legend(handles=handles, loc="best", fontsize=7.5)
    ax.set_xlabel(f"PC 1 ({var[0]*100:.1f}% of variance)"); ax.set_ylabel(f"PC 2 ({var[1]*100:.1f}%)")
    ax.set_title(f"Student encoder features, {n_feat} images per region (labels at region centres)",
                 loc="left", fontsize=10)
    _style(ax)
    _save(fig, out_dir, "fig25_feature_map")


def run(tag, metric="iou", conf_round=None, model_figs=False, compare_tags=None,
        owner_tag=None, alpha_tag="feddf_000_nodef"):
    out_dir = os.path.join(config.OUTPUT_DIR, "graphs_paper")
    names = _client_names(tag)
    m = METRIC_LABEL[metric].split(" ")[0]
    compare = list(dict.fromkeys(compare_tags or ["feddf_000_nodef", "feddf_000_nodef_a0.15_shuf", tag]))

    def _student_loss():
        rows = _read(tag, "rounds")
        return ([int(r["round"]) for r in rows], [float(r["student_distill_loss"]) for r in rows],
                "Global student (distillation)")

    jobs = [
        ("F1", lambda: all_clients_lines(tag, "clients_train", metric, f"Training {METRIC_LABEL[metric]}",
                                         f"Training {m} of all 11 clients (final local epoch of each round)",
                                         "fig1_clients_train", out_dir, names, ylim=(0, 100))),
        ("F1 panels", lambda: small_multiples(tag, "clients_train", metric,
                                              f"Training {m} per client (final local epoch of each round)",
                                              "fig1_clients_train_panels", out_dir, names)),
        ("F2", lambda: all_clients_lines(tag, "clients_test_rounds", metric, f"Test {METRIC_LABEL[metric]}",
                                         f"Test {m} of all 11 clients (each on its own TEST split)",
                                         "fig2_clients_test", out_dir, names, ylim=(0, 100))),
        ("F2 panels", lambda: small_multiples(tag, "clients_test_rounds", metric,
                                              f"Test {m} per client (own TEST split)",
                                              "fig2_clients_test_panels", out_dir, names)),
        ("F3", lambda: test_average(tag, metric, out_dir)),
        ("F4", lambda: confidence(tag, out_dir, names, conf_round)),
        ("F5", lambda: proxy_quality(tag, out_dir)),
        ("F6", lambda: proxy_quality_domains(tag, out_dir)),
        ("F7", lambda: expert_matrix(tag, out_dir, names)),
        ("F8", lambda: client_radar_single(tag, out_dir, names)),
        ("F8 panels", lambda: client_radar(tag, out_dir, names)),
        ("F9", lambda: all_clients_lines(tag, "clients_train", "train_loss", "Dice loss",
                                         "Dice loss of all 11 clients (training, real masks) "
                                         "and the global student (distillation)",
                                         "fig9_client_losses", out_dir, names, fmt="{:.3f}",
                                         student=_student_loss())),
        ("F9 panels", lambda: client_losses(tag, out_dir, names)),
        ("F10", lambda: student_loss(tag, out_dir)),
        ("F11", lambda: student_heldout(tag, metric, out_dir)),
        ("F12", lambda: heldout_regions(tag, metric, out_dir)),
        ("F13", lambda: adaptation(tag, out_dir, metric)),
        ("F14", lambda: student_vs_teachers(tag, out_dir, names, metric)),
        ("F16", lambda: communication(out_dir)),
        ("F17", lambda: method_overview(out_dir)),
        ("F18", lambda: vote_dilution(tag, out_dir, names)),
        ("F19", lambda: owner_weight_study(tag, out_dir, owner_tag)),
        ("F20", lambda: owner_weight_regions(tag, out_dir, owner_tag)),
        ("F21", lambda: ablation_runs(compare, out_dir, metric)),
        ("F22", lambda: alpha_sensitivity(out_dir, alpha_tag)),
        ("F23", lambda: all_clients_lines(tag, "student_on_client_global", metric,
                                          f"Student {METRIC_LABEL[metric]} on server-test",
                                          f"Global student on each client's server-test split, per round",
                                          "fig23_student_per_client", out_dir, names, ylim=(0, 100))),
        ("F24", lambda: resolution_scatter(tag, out_dir, names, metric)),
    ]
    if model_figs:
        jobs.append(("F25-F27", lambda: model_figures(tag, out_dir)))
    print(f"\n  [paper figures] tag={tag}  metric={metric}  ->  {out_dir}")
    for name, fn in jobs:
        try:
            fn()
        except FileNotFoundError as e:
            print(f"  {name} skipped — missing input: {e}")
        except Exception as e:
            print(f"  {name} FAILED — {type(e).__name__}: {e}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Paper figures from run_fedlmd.py's per-round logs")
    p.add_argument("--tag", default="feddf_000_nodef")
    p.add_argument("--metric", default="iou", choices=list(METRIC_LABEL))
    p.add_argument("--conf-round", type=int, default=None,
                   help="round for the confidence figure (default: final round)")
    p.add_argument("--model-figures", action="store_true",
                   help="also F25-F27, which run the trained student on the data (GPU recommended)")
    p.add_argument("--compare-tags", default=None,
                   help="comma-separated run tags for F21 (default: label-free, alpha-0.15, this run)")
    p.add_argument("--owner-tag", default=None,
                   help="tag holding the owner_weight_job.sh results for F19/F20 (default: found automatically)")
    p.add_argument("--alpha-tag", default="feddf_000_nodef",
                   help="tag holding the alpha_job.sh results for F22")
    a = p.parse_args()
    run(a.tag, a.metric, a.conf_round, model_figs=a.model_figures,
        compare_tags=a.compare_tags.split(",") if a.compare_tags else None,
        owner_tag=a.owner_tag, alpha_tag=a.alpha_tag)
