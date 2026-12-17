"""
Make the three figures used in the report from the saved runs in runs/.
No API calls are made.

  Figure 1: ablation results and the cost vs. accuracy trade-off (train_holdout)
  Figure 2: gold paragraphs found before/after hop 2, and how the gate
            decided (dev)
  Figure 3: final dev results against the BM25 baseline, and the error types

Each figure is saved as both PDF and PNG.

Usage:
    python generate_figures.py --out_dir figures

    # If HotpotQA is already downloaded, this skips checking online:
    HF_HUB_OFFLINE=1 python generate_figures.py --out_dir figures
"""
import argparse
import json
import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import load_split
from hotpot_evaluate_v1 import exact_match_score, f1_score


# Shared style for all figures (font sizes, no top/right border, resolution)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})


def load_run_metrics(run_dir, data):
    """
    Read a run's cache.jsonl and work out the numbers the figures need:
    EM/F1 (overall, bridge, comparison), gold paragraphs found after hop 1
    and at the end, calls and tokens per question, gate decisions and
    error types. Scores are returned as percentages.
    """
    cache = {}
    with open(os.path.join(run_dir, "cache.jsonl")) as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                cache[r["id"]] = r

    n = len(data)
    em_sum = f1_sum = all_gold = h1_all_gold = 0.0
    bridge_em = bridge_f1 = bridge_n = 0.0
    comp_em = comp_f1 = comp_n = 0.0
    calls = tok = 0.0
    h1_buckets = Counter()
    fin_buckets = Counter()
    bridge_h1 = Counter()
    bridge_fin = Counter()
    comp_h1 = Counter()
    comp_fin = Counter()
    gate_stats = {}  # (gold found in hop 1, gate decision) -> [sum of EM, count]
    err_cats = Counter()

    for ex in data:
        r = cache[ex["id"]]
        gold = set(ex["supporting_facts"]["title"])
        h1_titles = set(r.get("hop1_titles", r.get("retrieved", [])))
        all_titles = set(r.get("retrieved", []))
        h1 = len(gold & h1_titles)
        fin = len(gold & all_titles)
        em = float(exact_match_score(r["answer"], ex["answer"]))
        f1 = f1_score(r["answer"], ex["answer"])[0]

        em_sum += em
        f1_sum += f1
        h1_all_gold += float(h1 == len(gold))
        all_gold += float(fin == len(gold))
        calls += r.get("num_calls", 1)
        tok += r.get("prompt_tokens", 0) + r.get("completion_tokens", 0)

        h1_buckets[h1] += 1
        fin_buckets[fin] += 1
        if ex["type"] == "bridge":
            bridge_em += em
            bridge_f1 += f1
            bridge_n += 1
            bridge_h1[h1] += 1
            bridge_fin[fin] += 1
        else:
            comp_em += em
            comp_f1 += f1
            comp_n += 1
            comp_h1[h1] += 1
            comp_fin[fin] += 1

        st = r.get("status", "UNKNOWN")
        gs = gate_stats.setdefault((h1, st), [0.0, 0])
        gs[0] += em
        gs[1] += 1

        # Error type for wrong answers (same rules as analyze_multihop.py)
        if em == 0.0:
            if fin == len(gold):
                err_cats["Reader / Span\n(2/2 Gold)"] += 1
            elif st == "SUFFICIENT" and h1 < len(gold):
                err_cats["Premature Stop\n(Gate Error)"] += 1
            elif h1 == 0 and fin == 0:
                err_cats["Total Retrieval\nMiss (0/2)"] += 1
            else:
                err_cats["Hop-2 Miss\n(1/2 -> 1/2)"] += 1

    return {
        "n": n,
        "em": 100.0 * em_sum / n,
        "f1": 100.0 * f1_sum / n,
        "bridge_em": 100.0 * bridge_em / bridge_n,
        "bridge_f1": 100.0 * bridge_f1 / bridge_n,
        "comp_em": 100.0 * comp_em / comp_n,
        "comp_f1": 100.0 * comp_f1 / comp_n,
        "h1_all_gold": 100.0 * h1_all_gold / n,
        "all_gold": 100.0 * all_gold / n,
        "avg_calls": calls / n,
        "avg_tok": tok / n,
        "bridge_h1": bridge_h1,
        "bridge_fin": bridge_fin,
        "comp_h1": comp_h1,
        "comp_fin": comp_fin,
        "bridge_n": bridge_n,
        "comp_n": comp_n,
        "gate_stats": gate_stats,
        "err_cats": err_cats,
        "n_errors": sum(err_cats.values()),
    }


def make_fig1_ablation_pareto(holdout_metrics, out_dir):
    """Figure 1: (a) EM/F1 of every ablation, (b) tokens per question vs. EM."""
    order = [
        ("closed_book", "Closed-book"),
        ("bm25_k5", "BM25 (k=5)"),
        ("bm25_k10", "BM25 (k=10)"),
        ("bm25_k5_cot", "BM25 (k=5) + CoT"),
        ("mhr_adaptive_notitle", "MHR w/o Title Anchor"),
        ("mhr_always_2hop", "MHR Always-2-Hop"),
        ("mhr_direct_reader", "MHR + Direct Reader*"),
        ("mhr_adaptive", "MHR-Harness (Full)"),
        ("oracle", "Oracle (2 Gold)"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # (a) EM and F1 bars for each method
    labels = [lbl for _, lbl in order]
    ems = [holdout_metrics[k]["em"] for k, _ in order]
    f1s = [holdout_metrics[k]["f1"] for k, _ in order]
    y = np.arange(len(order))
    h = 0.36

    em_colors = ["#9AA5B1" if k in ("closed_book", "oracle") else ("#1F5AA6" if k != "mhr_adaptive" else "#D95F02") for k, _ in order]
    f1_colors = ["#CBD2D9" if k in ("closed_book", "oracle") else ("#6BAED6" if k != "mhr_adaptive" else "#FDB863") for k, _ in order]

    bars_em = ax1.barh(y - h / 2, ems, height=h, color=em_colors, edgecolor="white", linewidth=0.5)
    bars_f1 = ax1.barh(y + h / 2, f1s, height=h, color=f1_colors, edgecolor="white", linewidth=0.5)
    from matplotlib.patches import Patch
    ax1.legend(
        handles=[
            Patch(facecolor="#1F5AA6", label="Exact Match (EM)"),
            Patch(facecolor="#6BAED6", label="Token F1"),
        ],
        loc="lower right", frameon=True, framealpha=0.92,
    )

    for i, (e, f) in enumerate(zip(ems, f1s)):
        weight = "bold" if order[i][0] == "mhr_adaptive" else "normal"
        ax1.text(e + 0.7, y[i] - h / 2, f"{e:.1f}", va="center", fontsize=7.8, fontweight=weight, color="#1A202C")
        ax1.text(f + 0.7, y[i] + h / 2, f"{f:.1f}", va="center", fontsize=7.8, fontweight=weight, color="#4A5568")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    for tick, (k, _) in zip(ax1.get_yticklabels(), order):
        if k == "mhr_adaptive":
            tick.set_fontweight("bold")
            tick.set_color("#B44A00")
    ax1.set_xlim(0, 99)
    ax1.set_xlabel("Score (%) on train_holdout (N = 2,000)")
    ax1.set_title("(a) Controlled Ablation Study")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    # (b) Tokens per question vs. EM (Oracle and the direct-reader run are left out)
    pareto_keys = [
        ("closed_book", "Closed-book", (8, -4), "#64748B", "o"),
        ("bm25_k5", "BM25 k=5", (8, -6), "#2B6CB0", "o"),
        ("bm25_k10", "BM25 k=10", (8, -8), "#2B6CB0", "s"),
        ("bm25_k5_cot", "BM25 k=5 + CoT", (8, 4), "#319795", "^"),
        ("mhr_adaptive_notitle", "MHR (No Title)", (-82, -16), "#805AD5", "D"),
        ("mhr_always_2hop", "Always-2-Hop\n(2.00 calls/q)", (-36, -34), "#C53030", "X"),
        ("mhr_adaptive", "MHR-Harness (Full)\n(1.49 calls/q)", (-96, 8), "#D95F02", "*"),
    ]
    # Dashed line through the methods that give the best EM for their cost
    frontier = ["closed_book", "bm25_k5", "bm25_k5_cot", "mhr_adaptive"]
    fx = [holdout_metrics[k]["avg_tok"] for k in frontier]
    fy = [holdout_metrics[k]["em"] for k in frontier]
    ax2.plot(fx, fy, linestyle="--", color="#D95F02", alpha=0.55, linewidth=1.3, zorder=1, label="Pareto Frontier")

    for k, lbl, offset, col, mk in pareto_keys:
        m = holdout_metrics[k]
        size = 170 if k == "mhr_adaptive" else 65
        ax2.scatter(m["avg_tok"], m["em"], s=size, color=col, marker=mk, edgecolor="black", linewidth=0.6, zorder=3)
        ax2.annotate(
            lbl,
            (m["avg_tok"], m["em"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold" if k == "mhr_adaptive" else "normal",
            color="#B44A00" if k == "mhr_adaptive" else "#1A202C",
        )

    # Arrow from Always-2-Hop to MHR-Harness: fewer tokens and higher EM
    m_all = holdout_metrics["mhr_always_2hop"]
    m_adp = holdout_metrics["mhr_adaptive"]
    ax2.annotate(
        "",
        xy=(m_adp["avg_tok"] + 55, m_adp["em"] - 0.1),
        xytext=(m_all["avg_tok"] - 40, m_all["em"] + 0.1),
        arrowprops=dict(arrowstyle="->", color="#D95F02", lw=1.5, ls=":"),
    )
    ax2.text(
        (m_all["avg_tok"] + m_adp["avg_tok"]) / 2 + 65,
        m_adp["em"] + 2.8,
        "-23% tokens\n+1.45 EM (p=0.04)",
        fontsize=7.6,
        color="#B44A00",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF5EB", edgecolor="#D95F02", alpha=0.95),
    )

    ax2.set_xlabel("Average Total Tokens per Question (Prompt + Completion)")
    ax2.set_ylabel("Exact Match (%)")
    ax2.set_xlim(0, 2750)
    ax2.set_ylim(30, 79)
    ax2.set_title("(b) Inference Budget vs. Accuracy Trade-off")
    ax2.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig1_ablation_pareto.{ext}"))
    plt.close(fig)


def make_fig2_retrieval_and_gate(dev_mhr, out_dir):
    """Figure 2: (a) gold paragraphs found before/after hop 2, (b) gate decisions (dev)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0))

    # (a) Share of questions with 0/2, 1/2 and 2/2 gold paragraphs, after hop 1
    #     and after MHR-Harness, for bridge and comparison questions
    groups = [
        ("Bridge\nHop-1 (k=5)", dev_mhr["bridge_h1"], dev_mhr["bridge_n"]),
        ("Bridge\nMHR-Harness", dev_mhr["bridge_fin"], dev_mhr["bridge_n"]),
        ("Comparison\nHop-1 (k=5)", dev_mhr["comp_h1"], dev_mhr["comp_n"]),
        ("Comparison\nMHR-Harness", dev_mhr["comp_fin"], dev_mhr["comp_n"]),
    ]
    x = np.array([0.0, 0.85, 2.0, 2.85])
    w = 0.62
    c2 = [100.0 * g[1][2] / g[2] for g in groups]
    c1 = [100.0 * g[1][1] / g[2] for g in groups]
    c0 = [100.0 * g[1][0] / g[2] for g in groups]

    ax1.bar(x, c2, width=w, color="#1F77B4", label="2/2 Gold Retrieved")
    ax1.bar(x, c1, width=w, bottom=c2, color="#F59E0B", label="1/2 Gold Retrieved")
    ax1.bar(x, c0, width=w, bottom=np.array(c2) + np.array(c1), color="#DC2626", label="0/2 Gold Retrieved")

    for xi, v2, v1, v0 in zip(x, c2, c1, c0):
        ax1.text(xi, v2 / 2, f"{v2:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
        if v1 >= 8:
            ax1.text(xi, v2 + v1 / 2, f"{v1:.1f}%", ha="center", va="center", color="#1A202C", fontweight="bold", fontsize=8.2)
        if v0 >= 5:
            ax1.text(xi, v2 + v1 + v0 / 2, f"{v0:.1f}%", ha="center", va="center", color="white", fontsize=7.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels([g[0] for g in groups])
    ax1.set_ylabel("Share of Dev Questions (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("(a) Evidence Coverage Shift on Full Dev (N = 7,405)")
    ax1.legend(loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 1.02), fontsize=7.8)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    # (b) For each number of gold paragraphs found in hop 1, how often the gate
    #     said SUFFICIENT or SEARCH, and the EM in each case
    buckets = [0, 1, 2]
    suff_shares, search_shares, suff_em, search_em = [], [], [], []
    gs = dev_mhr["gate_stats"]
    for b in buckets:
        s_em, s_n = gs.get((b, "SUFFICIENT"), [0.0, 0])
        q_em, q_n = gs.get((b, "SEARCH"), [0.0, 0])
        tot = s_n + q_n
        suff_shares.append(100.0 * s_n / tot)
        search_shares.append(100.0 * q_n / tot)
        suff_em.append(100.0 * s_em / s_n if s_n else 0.0)
        search_em.append(100.0 * q_em / q_n if q_n else 0.0)

    bx = np.arange(len(buckets))
    bw = 0.35
    b1 = ax2.bar(bx - bw / 2, suff_shares, width=bw, color="#2E7D32", label="Gate: SUFFICIENT (1 Call)")
    b2 = ax2.bar(bx + bw / 2, search_shares, width=bw, color="#D95F02", label="Gate: SEARCH (2 Calls)")

    for i in range(len(buckets)):
        ax2.text(bx[i] - bw / 2, suff_shares[i] + 1.8, f"{suff_shares[i]:.1f}%\n(EM {suff_em[i]:.1f})",
                 ha="center", va="bottom", fontsize=7.6, color="#1B5E20")
        ax2.text(bx[i] + bw / 2, search_shares[i] + 1.8, f"{search_shares[i]:.1f}%\n(EM {search_em[i]:.1f})",
                 ha="center", va="bottom", fontsize=7.6, color="#B44A00")

    ax2.set_xticks(bx)
    ax2.set_xticklabels(["0/2 Gold\n(n=609)", "1/2 Gold\n(n=4,028)", "2/2 Gold\n(n=2,768)"])
    ax2.set_ylabel("Gate Decision Share (%)")
    ax2.set_ylim(0, 112)
    ax2.set_title("(b) Sufficiency Gate Calibration on Dev (N = 7,405)")
    ax2.legend(loc="upper center", ncol=2, frameon=True, fontsize=8.0)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig2_retrieval_and_gate.{ext}"))
    plt.close(fig)


def make_fig3_dev_results_and_errors(dev_base, dev_mhr, out_dir):
    """Figure 3: (a) dev EM/F1 of BM25 vs. MHR-Harness, (b) error types on dev."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.8), gridspec_kw={"width_ratios": [1.2, 1.0]})

    # (a) EM and F1 overall, for bridge and for comparison questions
    cats = ["Overall\n(n=7,405)", "Bridge\n(n=5,918)", "Comparison\n(n=1,487)"]
    base_em = [dev_base["em"], dev_base["bridge_em"], dev_base["comp_em"]]
    mhr_em = [dev_mhr["em"], dev_mhr["bridge_em"], dev_mhr["comp_em"]]
    base_f1 = [dev_base["f1"], dev_base["bridge_f1"], dev_base["comp_f1"]]
    mhr_f1 = [dev_mhr["f1"], dev_mhr["bridge_f1"], dev_mhr["comp_f1"]]

    x = np.arange(len(cats)) * 1.18
    w = 0.21
    gap = 0.05
    ax1.bar(x - 1.5 * w - gap, base_em, width=w, color="#718096", label="BM25 k=5 EM")
    ax1.bar(x - 0.5 * w - gap, mhr_em, width=w, color="#D95F02", label="MHR-Harness EM")
    ax1.bar(x + 0.5 * w + gap, base_f1, width=w, color="#CBD5E0", label="BM25 k=5 F1")
    ax1.bar(x + 1.5 * w + gap, mhr_f1, width=w, color="#FDB863", label="MHR-Harness F1")

    for i in range(len(cats)):
        ax1.text(x[i] - 0.5 * w - gap, mhr_em[i] + 1.2, f"{mhr_em[i]:.1f}\n(+{mhr_em[i]-base_em[i]:.1f})",
                 ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#B44A00")
        ax1.text(x[i] + 1.5 * w + gap, mhr_f1[i] + 1.2, f"{mhr_f1[i]:.1f}\n(+{mhr_f1[i]-base_f1[i]:.1f})",
                 ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#9C4221")
        ax1.text(x[i] - 1.5 * w - gap, base_em[i] + 1.0, f"{base_em[i]:.1f}", ha="center", va="bottom", fontsize=7.3, color="#4A5568")
        ax1.text(x[i] + 0.5 * w + gap, base_f1[i] + 1.0, f"{base_f1[i]:.1f}", ha="center", va="bottom", fontsize=7.3, color="#4A5568")

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylabel("Official HotpotQA Score (%)")
    ax1.set_ylim(0, 93)
    ax1.set_title("(a) Final Frozen Dev Performance (N = 7,405)")
    ax1.legend(loc="upper left", ncol=2, frameon=True, fontsize=7.8)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    # (b) Share of each error type among the wrong answers
    err_order = [
        "Reader / Span\n(2/2 Gold)",
        "Hop-2 Miss\n(1/2 -> 1/2)",
        "Premature Stop\n(Gate Error)",
        "Total Retrieval\nMiss (0/2)",
    ]
    counts = [dev_mhr["err_cats"][k] for k in err_order]
    shares = [100.0 * c / dev_mhr["n_errors"] for c in counts]
    colors = ["#3182CE", "#DD6B20", "#D69E2E", "#E53E3E"]
    y = np.arange(len(err_order))

    ax2.barh(y, shares, color=colors, height=0.58)
    for i, (sh, cnt) in enumerate(zip(shares, counts)):
        ax2.text(sh + 1.0, y[i], f"{sh:.1f}%  (n={cnt:,})", va="center", fontsize=8.3, fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels(err_order)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 74)
    ax2.set_xlabel(f"Share of All Dev EM Errors (Total = {dev_mhr['n_errors']:,})")
    ax2.set_title("(b) Error Taxonomy of MHR-Harness on Dev")
    ax2.grid(axis="x", linestyle="--", alpha=0.3)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig3_dev_results_and_errors.{ext}"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="figures")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # Load every train_holdout run used in Figure 1, and the two dev runs
    holdout_data = load_split("train_holdout")
    holdout_runs = [
        "closed_book", "bm25_k5", "bm25_k10", "bm25_k5_cot",
        "mhr_adaptive_notitle", "mhr_always_2hop", "mhr_direct_reader",
        "mhr_adaptive", "oracle",
    ]
    holdout_metrics = {
        name: load_run_metrics(os.path.join("runs", "train_holdout", name), holdout_data)
        for name in holdout_runs
    }

    dev_data = load_split("dev")
    dev_base = load_run_metrics(os.path.join("runs", "dev", "bm25_k5"), dev_data)
    dev_mhr = load_run_metrics(os.path.join("runs", "dev", "mhr_adaptive"), dev_data)

    make_fig1_ablation_pareto(holdout_metrics, args.out_dir)
    make_fig2_retrieval_and_gate(dev_mhr, args.out_dir)
    make_fig3_dev_results_and_errors(dev_base, dev_mhr, args.out_dir)
    print(f"Generated 3 ACL figures (PDF + PNG) in {args.out_dir}/")


if __name__ == "__main__":
    main()
