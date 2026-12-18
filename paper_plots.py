"""Paper versions of the selected figures (no titles), drawn from the result CSVs.

Usage: python paper_plots.py [--tag TAG] [--only fig2]   (default tag: the FL-LMD-WC run)
"""

import os, argparse

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import config
import paper_figures as pf

DEFAULT_TAG = "feddf_000_nodef_a0.15_shuf_w0.7"   # FL-LMD-WC, owner-weighted consensus

FILE_NAMES = {
    "fig2": "fig2_test_IoU_of_each_client_on_its_own_test_split_per_round",
    "fig7": "fig7_IoU_of_each_client_on_each_regions_proxy_images_round_1_selected_round_round_100",
    "fig9": "fig9_Dice_loss_of_each_client_training_and_the_global_student_distillation_per_round",
    "fig13": "fig13_held_out_TEST_IoU_mIoU_F1_of_the_student_zero_shot_and_few_shot_per_region",
    "fig14": "fig14_IoU_of_each_clients_own_model_and_the_global_student_on_client_TEST_selected_round",
    "fig20": "fig20_consensus_IoU_vs_real_proxy_masks_per_training_region_equal_vs_owner_weighted",
    "fig23": "fig23_IoU_of_the_global_student_on_each_clients_server_test_split_per_round",
    "fig24": "fig24_IoU_of_the_global_student_vs_sensor_and_ground_resolution_selected_round",
    "fig21": "fig21_IoU_of_the_student_at_the_selected_round_zero_shot_server_test_few_shot_three_runs",
}

# The full runs compared in fig21 (same default as paper_figures.py --compare-tags).
COMPARE_TAGS = ["feddf_000_nodef",                     # FL-LMD-LF: label-free, fixed order, equal weights
                "feddf_000_nodef_a0.15_shuf",          # FL-LMD-EQ: alpha 0.15, shuffled, equal weights
                "feddf_000_nodef_a0.15_shuf_w0.7"]     # FL-LMD-WC: alpha 0.15, shuffled, w 0.7


def _all_clients(tag, key, col, ylabel, fname, out_dir, ylim=None, fmt="{:.1f}", student=None):
    """All 11 client lines (hue = tier, marker = client), optionally with the student."""
    names = pf._client_names(tag)
    series = pf._by_cid(pf._read(tag, key), col)
    styles = pf._client_styles(names)
    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    ends, top = [], 0.0
    for cid in sorted(series):
        rs, vs = series[cid]
        s = styles.get(cid, {"color": pf.SLOT[0], "ls": "-", "marker": "o", "tier": 0, "k": 0})
        # Markers every 10 rounds, staggered within a tier so they don't pile up.
        ax.plot(rs, vs, color=s["color"], linestyle=s["ls"], linewidth=1.4,
                marker=s["marker"], markevery=(2 * s["k"], 10), markersize=5,
                markeredgecolor=pf.SURFACE, markeredgewidth=0.6)
        ends.append((rs[-1], vs[-1], f"{pf._short(names.get(cid, str(cid)))}  {fmt.format(vs[-1])}", s["color"]))
        top = max(top, max(vs))
    extra = ()
    if student is not None:
        rs, vs, label = student
        ax.plot(rs, vs, color=pf.INK, linewidth=2.0)
        ends.append((rs[-1], vs[-1], f"Student  {fmt.format(vs[-1])}", pf.INK))
        top = max(top, max(vs))
        extra = [("Server", [(plt.Line2D([], [], color=pf.INK, linewidth=2.0), label)])]
    lo, hi = ylim if ylim else (0.0, top * 1.08)
    ax.set_ylim(lo, hi)
    ax.set_xlim(0, max(e[0] for e in ends))
    pf._leader_labels(ax, ends, gap=(hi - lo) * 0.035, lo=lo, hi=hi)
    ax.set_xlabel("Communication round")
    ax.set_ylabel(ylabel)
    pf._tier_legend(ax, styles, names, extra=extra, loc="upper center", bbox_to_anchor=(0.5, -0.12),
                    fontsize=7.5)
    pf._style(ax)
    pf._save(fig, out_dir, fname)


def fig2_clients_test(tag, out_dir, metric="iou"):
    """Each client's own model on its own TEST split per round."""
    _all_clients(tag, "clients_test_rounds", metric, f"Test {pf.METRIC_LABEL[metric]}",
                 FILE_NAMES["fig2"], out_dir, ylim=(0, 100))


def fig9_client_losses(tag, out_dir, metric="iou"):
    """Client training Dice loss and student distillation loss per round."""
    rows = pf._read(tag, "rounds")
    student = ([int(r["round"]) for r in rows], [float(r["student_distill_loss"]) for r in rows],
               "Global student (distillation)")
    _all_clients(tag, "clients_train", "train_loss", "Dice loss", FILE_NAMES["fig9"], out_dir,
                 fmt="{:.3f}", student=student)


def fig7_expert_matrix(tag, out_dir, metric="iou"):
    """Expert matrix: each client model on each source domain's proxy images."""
    rows = pf._read(tag, "proxy_expert")
    last = max(int(r["round"]) for r in rows)
    best = pf._best_round(tag)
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
    cmap = LinearSegmentedColormap.from_list("blue_seq", pf.BLUE_RAMP)
    names = pf._client_names(tag)
    labels = [pf._short(names.get(c, str(c))) for c in cids]
    titles = {1: "Round 1", best: "Selected round on held-out VAL", last: f"Round {last}"}

    fig, axes = plt.subplots(1, len(rounds), figsize=(5.2 * len(rounds), 5.4), squeeze=False)
    for ax, rnd in zip(axes[0], rounds):
        im = ax.imshow(mats[rnd], cmap=cmap, vmin=0, vmax=vmax)
        ax.set_title(titles.get(rnd, f"Round {rnd}"), loc="left", fontsize=10)
        ax.set_xticks(range(len(cids))); ax.set_yticks(range(len(cids)))
        ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=7.5)
        ax.set_yticklabels(labels if ax is axes[0][0] else [], fontsize=7.5)
        for i in range(len(cids)):
            v = mats[rnd][i, i]
            if not np.isnan(v):
                ax.text(i, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                        color="#ffffff" if v > 0.55 * vmax else pf.INK)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0][0].set_ylabel("Client model")
    cb = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.025, pad=0.02)
    cb.set_label("IoU vs real proxy masks (%)", color=pf.INK2)
    cb.outline.set_visible(False)
    fig.supxlabel("Source domain of the proxy images", color=pf.INK2, fontsize=9, x=0.45, y=-0.03, va="top")
    pf._save(fig, out_dir, FILE_NAMES["fig7"])


def fig13_adaptation(tag, out_dir, metric="iou"):
    """Student zero-shot and adapted IoU, mIoU and F1 per unseen region."""
    rows = [r for r in pf._read(tag, "domain_adapt_individual") if r["init"] == "student"]
    regions = [pf._short(r["subdataset"]) for r in rows] + ["Mean"]
    panels = [("iou", "IoU (%)"), ("miou", "mIoU (%)"), ("f1", "F1 (%)")]
    bars = [("zs", "Zero-shot (ZT)", pf.SLOT[0]), ("ft", "Few-shot (FT)", pf.SLOT[1])]
    x = np.arange(len(regions), dtype=float)
    x[-1] += 0.5
    w = 0.38
    fig, axes = plt.subplots(1, len(panels), figsize=(12.6, 4.4), sharey=True)
    for ax, (m, ylabel) in zip(axes, panels):
        for j, (kind, label, color) in enumerate(bars):
            vals = [float(r[f"{kind}_test_{m}"]) for r in rows]
            vals.append(sum(vals) / len(vals))
            pos = x + (j - 0.5) * w
            ax.bar(pos, vals, width=w, color=color, label=label, zorder=2)
            for px, v in zip(pos, vals):
                ax.text(px, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=6.5, color=pf.INK2)
        ax.set_xticks(x)
        ax.set_xticklabels(regions, rotation=30, ha="right", fontsize=8)
        ax.get_xticklabels()[-1].set_fontweight("bold")
        ax.set_ylim(0, 100)
        ax.set_ylabel(ylabel)
        pf._style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8.5)
    pf._save(fig, out_dir, FILE_NAMES["fig13"])


def fig14_student_vs_teachers(tag, out_dir, metric="iou"):
    """Each client's own model vs the global student on the client's TEST split."""
    names = pf._client_names(tag)
    rows = pf._read(tag, "clients_test")
    best = pf._best_round(tag)
    rnd = best if any(int(r["round"]) == best for r in rows) else max(int(r["round"]) for r in rows)
    sel = sorted((r for r in rows if int(r["round"]) == rnd), key=lambda r: int(r["cid"]))
    cids = [int(r["cid"]) for r in sel]
    x = np.arange(len(cids)); w = 0.38
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.bar(x - w / 2 - 0.01, [float(r[metric]) for r in sel], width=w, color=pf.SLOT[0],
           label="Client's own model (teacher)")
    ax.bar(x + w / 2 + 0.01, [float(r[f"student_{metric}"]) for r in sel], width=w,
           color=pf.SLOT[1], label="Global student")
    ax.set_xticks(x)
    ax.set_xticklabels([pf._short(names.get(c, f"client {c}")) for c in cids], rotation=35, ha="right")
    ax.set_ylim(0, 100); ax.set_ylabel(f"{pf.METRIC_LABEL[metric]} on client TEST")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.03), ncol=2, borderaxespad=0)
    pf._style(ax)
    pf._save(fig, out_dir, FILE_NAMES["fig14"])


def fig20_owner_weight_regions(tag, out_dir, metric="iou"):
    """Consensus IoU per training region, equal vs owner-weighted."""
    ot = pf._owner_tag(tag)
    rows = pf._read(ot, "owner_weight_consensus")
    rnd = sorted({r["round"] for r in rows}, key=lambda s: int(s) if s.isdigit() else 10 ** 6)[0]
    ws = sorted({float(r["w"]) for r in rows})
    w_eq = min(ws)
    target = config.OWNER_WEIGHT if config.OWNER_WEIGHT is not None else 0.7
    w_ch = min(ws, key=lambda w: abs(w - target))
    per = {}
    for r in rows:
        if r["round"] == rnd and r["scope"] not in ("ALL", "REGION_MEAN"):
            per.setdefault(r["scope"], {})[float(r["w"])] = float(r["iou"])
    regs = sorted(per, key=lambda s: per[s][w_eq])
    x = np.arange(len(regs)); bw = 0.38
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    ax.bar(x - bw / 2 - 0.01, [per[s][w_eq] for s in regs], width=bw, color=pf.SLOT[0],
           label=f"equal weights (w = {pf._w_tick(w_eq)})")
    ax.bar(x + bw / 2 + 0.01, [per[s][w_ch] for s in regs], width=bw, color=pf.SLOT[1],
           label=f"owner-weighted (w = {w_ch:g})")
    ax.set_xticks(x); ax.set_xticklabels([pf._short(s) for s in regs], rotation=35, ha="right")
    ax.set_ylim(0, 100); ax.set_ylabel("Consensus vs real proxy masks, IoU (%)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.03), ncol=2, borderaxespad=0)
    pf._style(ax)
    pf._save(fig, out_dir, FILE_NAMES["fig20"])


def fig23_student_per_client(tag, out_dir, metric="iou"):
    """Global student on each client's server-test split per round."""
    _all_clients(tag, "student_on_client_global", metric, f"Student {pf.METRIC_LABEL[metric]} on server-test",
                 FILE_NAMES["fig23"], out_dir, ylim=(0, 100))


def fig24_resolution(tag, out_dir, metric="iou"):
    """Student IoU vs ground resolution and sensor at the selected round."""
    names = pf._client_names(tag)
    best = pf._best_round(tag)
    per = pf._gen(tag, "test", metric)
    rnd = best if best in per else max(per)
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    xs, ys, ts = [], [], []
    for reg, v in per[rnd].items():
        s, res = pf._sensor(reg)
        pf._scatter(ax, res, v, pf.SENSOR_COLOR[s], marker="D", size=46)
        xs.append(res); ys.append(v); ts.append(pf._short(reg))
    g = {int(r["cid"]): float(r[metric]) for r in pf._read(tag, "student_on_client_global")
         if int(r["round"]) == rnd}
    for cid, v in g.items():
        s, res = pf._sensor(names.get(cid, ""))
        pf._scatter(ax, res, v, pf.SENSOR_COLOR[s], hollow=True, size=40)
        xs.append(res); ys.append(v); ts.append(pf._short(names.get(cid, str(cid))))
    pf._point_labels(ax, xs, ys, ts, mult=1.07, gap=3.4, xtol=0.25, logx=True)
    ax.set_xscale("log"); ax.set_xlim(0.15, 9)
    ax.set_xticks([0.2, 0.5, 1, 2, 5]); ax.set_xticklabels(["0.2", "0.5", "1", "2", "5"])
    ax.set_ylim(0, 100); ax.set_xlabel("Ground resolution (m)")
    ax.set_ylabel(f"Student {pf.METRIC_LABEL[metric]}")
    handles = [plt.Line2D([], [], linestyle="none", marker="o", color=pf.SENSOR_COLOR["UAV"], label="UAV"),
               plt.Line2D([], [], linestyle="none", marker="o", color=pf.SENSOR_COLOR["SAT"], label="satellite"),
               plt.Line2D([], [], linestyle="none", marker="D", color=pf.INK2, label="unseen region, zero-shot TEST"),
               plt.Line2D([], [], linestyle="none", marker="o", markerfacecolor="none", color=pf.INK2,
                          label="training region, server-test")]
    ax.legend(handles=handles, loc="upper right", fontsize=7.5)
    pf._style(ax)
    pf._save(fig, out_dir, FILE_NAMES["fig24"])


def fig21_ablation_bars(tag, out_dir, metric="iou"):
    """Student at the selected round per full run: zero-shot, server-test and adapted."""
    runs = []
    for t in COMPARE_TAGS:
        per = pf._gen(t, "test", metric)
        best = int(pf._history(t).get("best_round", -1))
        zt = np.mean(list(per[best].values())) if best in per else np.nan
        ft = np.mean([float(r[f"ft_test_{metric}"]) for r in pf._read(t, "domain_adapt_individual")
                      if r["init"] == "student"])
        try:
            st = np.mean([float(r[metric]) for r in pf._read(t, "student_on_client_global")
                          if int(r["round"]) == best])
        except FileNotFoundError:
            st = np.nan
        runs.append((t, zt, st, ft))
    groups = ["zero-shot TEST", "server-test (in-domain)", "few-shot TEST"]
    x = np.arange(len(groups)); bw = 0.8 / len(runs)
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for i, (t, zt, st, ft) in enumerate(runs):
        vals = [zt, st, ft]
        pos = x - 0.4 + bw * (i + 0.5)
        ax.bar(pos, [0 if np.isnan(v) else v for v in vals], width=bw * 0.94, color=pf.SLOT[i % 3])
        for p_, v in zip(pos, vals):
            ax.text(p_, (0 if np.isnan(v) else v) + 1.2, "n/a" if np.isnan(v) else f"{v:.1f}",
                    ha="center", fontsize=7, color=pf.INK2)
    ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=8.5)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=pf.SLOT[i % 3]) for i in range(len(runs))],
              labels=[pf._run_label(r[0]) for r in runs], loc="upper left", fontsize=7.5)
    ax.set_ylim(0, 100); ax.set_ylabel(f"{pf.METRIC_LABEL[metric]} at the selected round")
    pf._style(ax)
    pf._save(fig, out_dir, FILE_NAMES["fig21"])


FIGURES = {
    "fig2": fig2_clients_test,
    "fig7": fig7_expert_matrix,
    "fig9": fig9_client_losses,
    "fig13": fig13_adaptation,
    "fig14": fig14_student_vs_teachers,
    "fig20": fig20_owner_weight_regions,
    "fig23": fig23_student_per_client,
    "fig24": fig24_resolution,
    "fig21": fig21_ablation_bars,
}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Clean paper figures from the result CSVs")
    p.add_argument("--tag", default=DEFAULT_TAG)
    p.add_argument("--metric", default="iou", choices=list(pf.METRIC_LABEL))
    p.add_argument("--only", default=None, help=f"comma-separated subset of: {', '.join(FIGURES)}")
    args = p.parse_args()
    out_dir = os.path.join(config.OUTPUT_DIR, "graphs_paper_clean")
    chosen = args.only.split(",") if args.only else list(FIGURES)
    print(f"Clean paper figures for {args.tag} -> {out_dir}")
    for key in chosen:
        FIGURES[key.strip()](args.tag, out_dir, metric=args.metric)
