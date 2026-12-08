"""
朝花夕拾（Zhaohua Xishi）· DeepSeek vs GLM-5.3-Flash 同套评测横向对比图表生成器
读取 benchmarks/results/raw_results_deepseek.json 与 raw_results_glm.json，
在 benchmarks/charts/ 输出 05_deepseek_vs_glm.png（220 DPI，2×2 综合对比看板）。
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
DS_FILE = BENCH_DIR / "results" / "raw_results_deepseek.json"
GLM_FILE = BENCH_DIR / "results" / "raw_results_glm.json"
CHARTS_DIR = BENCH_DIR / "charts"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "#FFFFFF"
plt.rcParams["axes.facecolor"] = "#FFFFFF"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.9

C_DS = "#0F766E"   # DeepSeek-Chat (Teal)
C_GLM = "#4F46E5"  # GLM-5.3-Flash (Indigo)


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax.set_axisbelow(True)


def _neg_faith(data: dict[str, Any], mode: str = "full") -> float:
    return float(data["phase3_ablation"]["summary"][mode]["by_category"].get("negative_reject", {}).get("faithfulness", 0.0))


def plot_comparison(ds: dict[str, Any], glm: dict[str, Any]) -> Path:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.6), dpi=220)
    (ax1, ax2), (ax3, ax4) = axes

    ds_full_ov = ds["phase3_ablation"]["summary"]["full"]["overall"]
    glm_full_ov = glm["phase3_ablation"]["summary"]["full"]["overall"]
    ds_full_cat = ds["phase3_ablation"]["summary"]["full"]["by_category"]
    glm_full_cat = glm["phase3_ablation"]["summary"]["full"]["by_category"]

    # ---------------- 1. 左上：检索层硬指标对比（Full 模式） ----------------
    ret_labels = ["总体\nRecall@5", "总体\nMRR", "总体\n全证据覆盖", "多跳\n全证据覆盖", "跨词面标签\nRecall@5"]
    ds_ret = [
        ds_full_ov["recall_at_5"],
        ds_full_ov["mrr"],
        ds_full_ov["full_coverage"],
        ds_full_cat["multi_hop"]["full_coverage"],
        ds_full_cat["tag_semantic"]["recall_at_5"],
    ]
    glm_ret = [
        glm_full_ov["recall_at_5"],
        glm_full_ov["mrr"],
        glm_full_ov["full_coverage"],
        glm_full_cat["multi_hop"]["full_coverage"],
        glm_full_cat["tag_semantic"]["recall_at_5"],
    ]
    x1 = np.arange(len(ret_labels))
    w = 0.34
    b1 = ax1.bar(x1 - w / 2, ds_ret, width=w, label="DeepSeek-Chat", color=C_DS, zorder=3, edgecolor="#FFFFFF")
    b2 = ax1.bar(x1 + w / 2, glm_ret, width=w, label="GLM-5.3-Flash", color=C_GLM, zorder=3, edgecolor="#FFFFFF")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1E293B")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(ret_labels, fontsize=9.4)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("得分（%）", fontsize=9.8)
    ax1.set_title("① 检索层硬指标对比（朝花夕拾 Full 模式）", fontsize=11.8, fontweight="bold", pad=10, color="#0F172A")
    _style_ax(ax1)
    ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=9)

    # ---------------- 2. 右上：生成层盲评质量对比（同一 DeepSeek 裁判） ----------------
    gen_labels = ["忠实度\nFaithfulness", "切题准确\nRelevancy", "多跳整合\nComprehensiveness", "引用准确\nCitation Acc.", "库外拒答\nNeg. Faith."]
    ds_gen = [
        ds_full_ov["faithfulness"],
        ds_full_ov["answer_relevancy"],
        ds_full_ov["comprehensiveness"],
        ds_full_ov["citation_accuracy"],
        _neg_faith(ds, "full"),
    ]
    glm_gen = [
        glm_full_ov["faithfulness"],
        glm_full_ov["answer_relevancy"],
        glm_full_ov["comprehensiveness"],
        glm_full_ov["citation_accuracy"],
        _neg_faith(glm, "full"),
    ]
    x2 = np.arange(len(gen_labels))
    b3 = ax2.bar(x2 - w / 2, ds_gen, width=w, label="DeepSeek-Chat", color=C_DS, zorder=3, edgecolor="#FFFFFF")
    b4 = ax2.bar(x2 + w / 2, glm_gen, width=w, label="GLM-5.3-Flash", color=C_GLM, zorder=3, edgecolor="#FFFFFF")
    for bars in (b3, b4):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 1.3, f"{v:.1f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1E293B")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(gen_labels, fontsize=9.2)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("盲评得分（满分 100）", fontsize=9.8)
    ax2.set_title("② 生成层盲评对比（统一裁判：DeepSeek-Chat）", fontsize=11.8, fontweight="bold", pad=10, color="#0F172A")
    _style_ax(ax2)
    ax2.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=9)

    # ---------------- 3. 左下：建库图谱密度与响应速度对比 ----------------
    p1_ds = ds["phase1_indexing"]
    p1_glm = glm["phase1_indexing"]
    eng_labels = ["建库耗时\n(秒, 越低越快)", "建库 Token\n(千 Tok)", "图谱节点\n(个)", "图谱关系边\n(条)", "单题端到端 P50\n(秒, 越低越快)"]
    ds_eng = [
        round(p1_ds["elapsed_ms"] / 1000.0, 1),
        round(p1_ds["meter"]["total_tokens"] / 1000.0, 1),
        float(p1_ds["graph_stats"]["nodes"]),
        float(p1_ds["graph_stats"]["edges"]),
        round(ds_full_ov["total_p50_ms"] / 1000.0, 1),
    ]
    glm_eng = [
        round(p1_glm["elapsed_ms"] / 1000.0, 1),
        round(p1_glm["meter"]["total_tokens"] / 1000.0, 1),
        float(p1_glm["graph_stats"]["nodes"]),
        float(p1_glm["graph_stats"]["edges"]),
        round(glm_full_ov["total_p50_ms"] / 1000.0, 1),
    ]
    x3 = np.arange(len(eng_labels))
    b5 = ax3.bar(x3 - w / 2, ds_eng, width=w, label="DeepSeek-Chat", color=C_DS, zorder=3, edgecolor="#FFFFFF")
    b6 = ax3.bar(x3 + w / 2, glm_eng, width=w, label="GLM-5.3-Flash", color=C_GLM, zorder=3, edgecolor="#FFFFFF")
    max_y3 = max(ds_eng + glm_eng) * 1.18
    for bars in (b5, b6):
        for b in bars:
            v = b.get_height()
            txt = f"{v:.0f}" if v >= 50 else f"{v:.1f}"
            ax3.text(b.get_x() + b.get_width() / 2, v + max_y3 * 0.015, txt, ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1E293B")
    ax3.set_xticks(x3)
    ax3.set_xticklabels(eng_labels, fontsize=9.1)
    ax3.set_ylim(0, max_y3)
    ax3.set_ylabel("实测数值", fontsize=9.8)
    ax3.set_title("③ 24 篇建库图谱规模与端到端延迟对比", fontsize=11.8, fontweight="bold", pad=10, color="#0F172A")
    _style_ax(ax3)
    ax3.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=9)

    # ---------------- 4. 右下：6 轮连续对话 Prefix Caching 命中率曲线 ----------------
    ds_turns = ds["phase4_prompt_cache"]["turns"]
    glm_turns = glm["phase4_prompt_cache"]["turns"]
    t_idx = [t["turn"] for t in ds_turns]
    ds_rates = [t["cache_hit_rate_pct"] for t in ds_turns]
    glm_rates = [t["cache_hit_rate_pct"] for t in glm_turns]

    ax4.plot(t_idx, ds_rates, marker="o", linewidth=2.6, markersize=7, color=C_DS,
             label=f"DeepSeek-Chat (T2-6均值 {ds['phase4_prompt_cache']['avg_cache_hit_rate_turn2_to_6_pct']}%)")
    ax4.plot(t_idx, glm_rates, marker="s", linewidth=2.6, markersize=7, color=C_GLM,
             label=f"GLM-5.3-Flash (T2-6均值 {glm['phase4_prompt_cache']['avg_cache_hit_rate_turn2_to_6_pct']}%)")
    for x_v, y_d, y_g in zip(t_idx, ds_rates, glm_rates):
        ax4.text(x_v, y_d + 2.8, f"{y_d:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_DS)
        offset_g = -5.5 if abs(y_g - y_d) < 9 and y_g <= y_d else 2.8
        va_g = "top" if offset_g < 0 else "bottom"
        ax4.text(x_v, y_g + offset_g, f"{y_g:.1f}%", ha="center", va=va_g, fontsize=8.2, fontweight="bold", color=C_GLM)
    ax4.set_xticks(t_idx)
    ax4.set_xticklabels([f"Turn {i}" for i in t_idx], fontsize=9.5)
    ax4.set_ylim(-4, 108)
    ax4.set_ylabel("输入前缀缓存命中率（%）", fontsize=9.8)
    ax4.set_title("④ 6 轮多轮追问 Prefix Caching 真实命中率曲线", fontsize=11.8, fontweight="bold", pad=10, color="#0F172A")
    _style_ax(ax4)
    ax4.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.8)

    fig.suptitle(
        "朝花夕拾 · DeepSeek-Chat vs GLM-5.3-Flash 同套全链路对比（Embedding/Rerank 均固定为 BAAI/bge-m3 + bge-reranker-v2-m3）",
        fontsize=13.2,
        fontweight="bold",
        y=0.985,
        color="#0F172A",
    )
    fig.tight_layout(rect=[0, 0.01, 1, 0.955])
    out = CHARTS_DIR / "05_deepseek_vs_glm.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def main() -> None:
    ds = json.loads(DS_FILE.read_text(encoding="utf-8"))
    glm = json.loads(GLM_FILE.read_text(encoding="utf-8"))
    out = plot_comparison(ds, glm)
    print(f"✅ 已生成跨模型对比图表：{out}")


if __name__ == "__main__":
    main()
