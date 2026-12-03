"""Plots from bench/results/summary.csv -> docs/figures/*.png.

python -m bench.plot [--csv bench/results/summary.csv] [--out docs/figures]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# Fixed, colorblind-safe colors per configuration so every figure reads the same way.
COLORS = {
    "vllm": "#1b6ac9",
    "vllm_eager": "#7aa6e0",
    "miniserve": "#d9480f",
    "mini_reference_attn": "#f59f00",
    "mini_contiguous": "#a61e4d",
    "mini_static": "#5f3dc4",
    "spec_k2": "#2b8a3e",
    "spec_k4": "#40c057",
    "spec_k6": "#8ce99a",
}


def _color(tag: str) -> str:
    return COLORS.get(tag, "#495057")


def _load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Keep only the latest result for each (tag, workload, mode, level).
    return df.drop_duplicates(subset=["tag", "workload", "mode", "level"], keep="last")


def _errline(ax, sub: pd.DataFrame, metric: str, tag: str, label: str | None = None) -> None:
    sub = sub.sort_values("level")
    ax.errorbar(
        sub["level"],
        sub[f"{metric}_mean"],
        yerr=sub[f"{metric}_std"],
        marker="o",
        capsize=3,
        color=_color(tag),
        label=label or tag,
        linewidth=2,
    )


def throughput_vs_concurrency(df: pd.DataFrame, out: Path, tags: list[str]) -> None:
    cc = df[df["mode"] == "concurrency"]
    for wl in cc["workload"].unique():
        fig, ax = plt.subplots(figsize=(6, 4))
        for tag in tags:
            sub = cc[(cc["tag"] == tag) & (cc["workload"] == wl)]
            if len(sub):
                _errline(ax, sub, "output_throughput", tag)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("concurrent requests")
        ax.set_ylabel("output tokens / s")
        ax.set_title(f"Throughput vs concurrency ({wl})")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out / f"throughput_{wl}.png", dpi=150)
        plt.close(fig)


def latency_percentiles(df: pd.DataFrame, out: Path, tags: list[str], level: int = 16) -> None:
    cc = df[(df["mode"] == "concurrency") & (df["level"] == level)]
    for wl in cc["workload"].unique():
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
        for ax, metric in zip(axes, ["ttft_ms", "tpot_ms"], strict=True):
            rows = [(t, cc[(cc["tag"] == t) & (cc["workload"] == wl)]) for t in tags]
            rows = [(t, r.iloc[0]) for t, r in rows if len(r)]
            width = 0.8 / max(len(rows), 1)
            for i, (t, r) in enumerate(rows):
                xs = [j + i * width for j in range(2)]
                ys = [r[f"{metric}_p50_mean"], r[f"{metric}_p99_mean"]]
                es = [r[f"{metric}_p50_std"], r[f"{metric}_p99_std"]]
                ax.bar(xs, ys, width, yerr=es, capsize=2, color=_color(t), label=t)
            ax.set_xticks([j + width * (len(rows) - 1) / 2 for j in range(2)], ["p50", "p99"])
            ax.set_ylabel(metric.replace("_ms", " (ms)").upper())
            ax.grid(axis="y", alpha=0.3)
        axes[0].legend(frameon=False, fontsize=8)
        fig.suptitle(f"Latency at concurrency {level} ({wl})")
        fig.tight_layout()
        fig.savefig(out / f"latency_c{level}_{wl}.png", dpi=150)
        plt.close(fig)


def ablation_bars(
    df: pd.DataFrame, out: Path, base: str, tags: list[str], workload: str, level: int, name: str
) -> None:
    cc = df[(df["mode"] == "concurrency") & (df["workload"] == workload) & (df["level"] == level)]
    ref = cc[cc["tag"] == base]
    if not len(ref):
        return
    ref_v = ref.iloc[0]["output_throughput_mean"]
    present = [t for t in [base, *tags] if len(cc[cc["tag"] == t])]
    vals = [cc[cc["tag"] == t].iloc[0]["output_throughput_mean"] / ref_v for t in present]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(present, vals, color=[_color(t) for t in present])
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.2f}x", ha="center", va="bottom")
    ax.axhline(1.0, color="#868e96", linewidth=1)
    ax.set_ylabel(f"throughput relative to {base}")
    ax.set_title(f"{name} ({workload}, concurrency {level})")
    fig.tight_layout()
    fig.savefig(out / f"ablation_{name.replace(' ', '_')}.png", dpi=150)
    plt.close(fig)


def spec_speedup(df: pd.DataFrame, out: Path, workload: str = "chat") -> None:
    cc = df[(df["mode"] == "concurrency") & (df["workload"] == workload)]
    base = cc[cc["tag"] == "miniserve"].set_index("level")["output_throughput_mean"]
    if base.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for tag in ["spec_k2", "spec_k4", "spec_k6"]:
        sub = cc[cc["tag"] == tag].set_index("level")["output_throughput_mean"]
        common = sub.index.intersection(base.index)
        if len(common):
            ax.plot(
                common,
                sub[common] / base[common],
                marker="o",
                color=_color(tag),
                label=tag,
                linewidth=2,
            )
    ax.axhline(1.0, color="#868e96", linewidth=1)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("concurrent requests")
    ax.set_ylabel("throughput vs spec off")
    ax.set_title(f"Speculative decoding speedup ({workload})")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "spec_speedup.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="bench/results/summary.csv")
    ap.add_argument("--out", default="docs/figures")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = _load(Path(args.csv))
    throughput_vs_concurrency(df, out, ["miniserve", "vllm", "vllm_eager"])
    latency_percentiles(df, out, ["miniserve", "vllm"])
    ablation_bars(
        df,
        out,
        "miniserve",
        ["mini_reference_attn", "mini_contiguous", "mini_static"],
        "fixed",
        64,
        "MiniServe ablations",
    )
    spec_speedup(df, out)
    print("figures written to", out)


if __name__ == "__main__":
    main()
