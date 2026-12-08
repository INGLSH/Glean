"""
朝花夕拾（Zhaohua Xishi）· 公开学术多跳基准（HotpotQA 100 题 / 991 段落）可视化图表生成器
读取 benchmarks/results/public_hotpotqa_glm.json，输出 220 DPI 对比图：
  benchmarks/charts/06_hotpotqa_public_benchmark.png
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
RAW_FILE = BENCH_DIR / "results" / "public_hotpotqa_glm.json"
CHARTS_DIR = BENCH_DIR / "charts"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "#FFFFFF"
plt.rcParams["axes.facecolor"] = "#FFFFFF"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.9

MODE_ORDER = ["rag_only", "kg_rag", "full"]
MODE_META = {
    "rag_only": {"label": "RAG-Only (bge-m3+reranker)", "color": "#94A3B8"},
    "kg_rag": {"label": "KG + RAG (2-Hop 图谱)", "color": "#3B82F6"},
    "full": {"label": "朝花夕拾 Full (GLM-5.3-Flash)", "color": "#4F46E5"},
}


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax.set_axisbelow(True)


def plot_hotpotqa(data: dict[str, Any]) -> Path:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = data["evaluation"]["summary"]
    active = [m for m in MODE_ORDER if m in summary]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.8), dpi=220, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # ---------------- 左图：100 题总体检索 + QA 指标对比 ----------------
    metrics = [
        ("recall_at_2", "Recall@2"),
        ("recall_at_5", "Recall@5"),
        ("full_cov_at_5", "全证据@5"),
        ("full_cov_at_8", "全证据@8"),
        ("mrr", "MRR"),
        ("em", "官方 EM"),
        ("f1", "官方 F1"),
    ]
    x = np.arange(len(metrics))
    w = 0.25
    for idx, mid in enumerate(active):
        ov = summary[mid]["overall"]
        vals = [ov[k] for k, _ in metrics]
        offset = (idx - (len(active) - 1) / 2) * w
        bars = ax1.bar(
            x + offset,
            vals,
            width=w,
            label=MODE_META[mid]["label"],
            color=MODE_META[mid]["color"],
            zorder=3,
            edgecolor="#FFFFFF",
            linewidth=0.6,
        )
        for b, v in zip(bars, vals):
            ax1.text(
                b.get_x() + b.get_width() / 2,
                v + 1.4,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="#1E293B",
                fontweight="bold" if mid == "full" else "normal",
            )

    # 参考线：HippoRAG 2 (ICML 2025, 7B NV-Embed-v2 + Llama-3.3-70B) 官方 HotpotQA Recall@5
    ax1.axhline(96.3, color="#DC2626", linestyle="--", linewidth=1.3, alpha=0.8, zorder=2, label="HippoRAG 2 论文参考 (R@5=96.3%, 7B向量)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in metrics], fontsize=9.2)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("得分（% / 满分 100）", fontsize=9.8)
    ax1.set_title("① 100 道官方 HotpotQA Hard 题全指标消融（991 篇池化维基段落）", fontsize=11.4, fontweight="bold", pad=10, color="#0F172A")
    _style_ax(ax1)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=8.5)

    # ---------------- 右图：Bridge (79题) vs Comparison (21题) 拆解 ----------------
    sub_metrics = [
        ("bridge", "recall_at_5", "Bridge\nR@5"),
        ("bridge", "full_cov_at_5", "Bridge\n全证据@5"),
        ("bridge", "f1", "Bridge\nF1"),
        ("comparison", "recall_at_5", "Comparison\nR@5"),
        ("comparison", "full_cov_at_5", "Comparison\n全证据@5"),
        ("comparison", "f1", "Comparison\nF1"),
    ]
    x2 = np.arange(len(sub_metrics))
    for idx, mid in enumerate(active):
        bt = summary[mid]["by_type"]
        vals = [bt.get(t, {}).get(k, 0.0) for t, k, _ in sub_metrics]
        offset = (idx - (len(active) - 1) / 2) * w
        bars = ax2.bar(
            x2 + offset,
            vals,
            width=w,
            label=MODE_META[mid]["label"],
            color=MODE_META[mid]["color"],
            zorder=3,
            edgecolor="#FFFFFF",
            linewidth=0.6,
        )
        for b, v in zip(bars, vals):
            ax2.text(
                b.get_x() + b.get_width() / 2,
                v + 1.4,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#1E293B",
                fontweight="bold" if mid == "full" else "normal",
            )

    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, _, lbl in sub_metrics], fontsize=8.8)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("得分（% / 满分 100）", fontsize=9.8)
    ax2.set_title("② 桥接多跳 (Bridge, 79题) vs 对比多跳 (Comparison, 21题)", fontsize=11.4, fontweight="bold", pad=10, color="#0F172A")
    _style_ax(ax2)

    meta = data["meta"]
    fig.suptitle(
        f"朝花夕拾 · 公开学术多跳基准 HotpotQA 实测（GLM-5.3-Flash | {meta['num_passages']} 篇维基段落 | 总耗 {meta['total_tokens']/1e6:.2f}M Tokens）",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
        color="#0F172A",
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    out = CHARTS_DIR / "06_hotpotqa_public_benchmark.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def main() -> None:
    data = json.loads(RAW_FILE.read_text(encoding="utf-8"))
    out = plot_hotpotqa(data)
    print(f"✅ 已生成 HotpotQA 公开基准对比图：{out}")


if __name__ == "__main__":
    main()
