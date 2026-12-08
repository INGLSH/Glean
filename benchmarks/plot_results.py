"""
朝花夕拾（Zhaohua Xishi）· 开源评测结果高清可视化图表生成器
读取 benchmarks/results/raw_results.json，在 benchmarks/charts/ 输出 4 张可直接嵌入 GitHub README 的 220 DPI 图表：
  1. 01_retrieval_ablation.png      — 检索层硬指标消融对比（总体 + 5 类复杂场景拆解）
  2. 02_answer_quality.png          — 生成层四维质量盲评（雷达图 + 精准柱状图）
  3. 03_incremental_and_cache.png   — 增量更新成本节省 + 6 轮对话 Prefix Caching 命中率曲线
  4. 04_local_scalability.png       — 单机 5 万切片向量与 5 千节点图谱扩展性压测曲线
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
RAW_FILE = BENCH_DIR / "results" / "raw_results.json"
CHARTS_DIR = BENCH_DIR / "charts"

# Windows / macOS / Linux 中文字体优雅回退
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "#FFFFFF"
plt.rcParams["axes.facecolor"] = "#FFFFFF"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.9

MODE_ORDER = ["rag_only", "kg_only", "kg_rag", "full"]
MODE_META = {
    "rag_only": {"label": "RAG-Only (基线)", "color": "#94A3B8"},
    "kg_only": {"label": "KG-Only (纯图谱)", "color": "#F59E0B"},
    "kg_rag": {"label": "KG + RAG (双路)", "color": "#3B82F6"},
    "full": {"label": "朝花夕拾 Full", "color": "#0F766E"},
}

CAT_ORDER = ["single_hop", "multi_hop", "tag_semantic", "global_synthesis", "multiturn_coref"]
CAT_LABELS = {
    "single_hop": "单跳事实",
    "multi_hop": "跨笔记多跳",
    "tag_semantic": "跨词面多标签",
    "global_synthesis": "全局归纳",
    "multiturn_coref": "多轮指代",
}


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax.set_axisbelow(True)


def plot_01_retrieval_ablation(data: dict[str, Any]) -> Path:
    summary = data["phase3_ablation"]["summary"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=220, gridspec_kw={"width_ratios": [1.0, 1.32]})

    # 左图：总体检索硬指标
    metrics = [
        ("recall_at_5", "Recall@5 (%)"),
        ("mrr", "MRR (%)"),
        ("full_coverage", "多跳全证据覆盖率 (%)"),
    ]
    x = np.arange(len(metrics))
    w = 0.19
    for idx, mid in enumerate(MODE_ORDER):
        ov = summary[mid]["overall"]
        vals = [ov[k] for k, _ in metrics]
        offset = (idx - 1.5) * w
        bars = ax1.bar(x + offset, vals, width=w, label=MODE_META[mid]["label"], color=MODE_META[mid]["color"], zorder=3, edgecolor="#FFFFFF", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, color="#334155", fontweight="bold" if mid == "full" else "normal")

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in metrics], fontsize=10)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("得分（%）", fontsize=10)
    ax1.set_title("检索层总体硬指标对比（21 道正样本）", fontsize=12, fontweight="bold", pad=12, color="#0F172A")
    _style_ax(ax1)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False, fontsize=8.8)

    # 右图：分 5 类复杂场景 Recall@5 拆解
    x2 = np.arange(len(CAT_ORDER))
    w2 = 0.19
    for idx, mid in enumerate(MODE_ORDER):
        by_cat = summary[mid]["by_category"]
        vals = [by_cat.get(c, {}).get("recall_at_5", 0.0) for c in CAT_ORDER]
        offset = (idx - 1.5) * w2
        bars = ax2.bar(x2 + offset, vals, width=w2, label=MODE_META[mid]["label"], color=MODE_META[mid]["color"], zorder=3, edgecolor="#FFFFFF", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.0f}", ha="center", va="bottom", fontsize=7.2, color="#334155", fontweight="bold" if mid == "full" else "normal")

    ax2.set_xticks(x2)
    ax2.set_xticklabels([CAT_LABELS[c] for c in CAT_ORDER], fontsize=9.8)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Recall@5（%）", fontsize=10)
    ax2.set_title("5 类复杂场景检索 Recall@5 拆解", fontsize=12, fontweight="bold", pad=12, color="#0F172A")
    _style_ax(ax2)

    fig.suptitle("朝花夕拾 · 检索层消融评测（参考 HippoRAG 2 / LightRAG 分层场景）", fontsize=13.5, fontweight="bold", y=0.99, color="#0F172A")
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    out = CHARTS_DIR / "01_retrieval_ablation.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_02_answer_quality(data: dict[str, Any]) -> Path:
    summary = data["phase3_ablation"]["summary"]
    fig = plt.figure(figsize=(14.4, 5.7), dpi=220)
    ax1 = fig.add_subplot(1, 2, 1, polar=True)
    ax2 = fig.add_subplot(1, 2, 2)

    dims = [
        ("faithfulness", "忠实度\nFaithfulness"),
        ("answer_relevancy", "切题度\nRelevancy"),
        ("comprehensiveness", "多跳完整度\nComprehensiveness"),
        ("citation_accuracy", "引用准确率\nCitation"),
    ]
    angles = np.linspace(0, 2 * math.pi, len(dims), endpoint=False).tolist()
    angles += angles[:1]

    ax1.set_theta_offset(math.pi / 2)
    ax1.set_theta_direction(-1)
    ax1.set_xticks(angles[:-1])
    ax1.set_xticklabels([lbl for _, lbl in dims], fontsize=9.5, color="#1E293B")
    ax1.tick_params(axis="x", pad=15)
    ax1.set_ylim(0, 105)
    ax1.set_yticks([20, 40, 60, 80, 100])
    ax1.set_yticklabels(["20", "40", "60", "80", "100"], fontsize=7.5, color="#64748B")
    ax1.grid(color="#CBD5E1", linestyle="--", alpha=0.6)
    ax1.spines["polar"].set_color("#CBD5E1")

    for mid in MODE_ORDER:
        ov = summary[mid]["overall"]
        vals = [ov[k] for k, _ in dims]
        vals += vals[:1]
        lw = 2.6 if mid == "full" else 1.7
        alpha_fill = 0.18 if mid == "full" else 0.06
        ax1.plot(angles, vals, linewidth=lw, label=MODE_META[mid]["label"], color=MODE_META[mid]["color"], marker="o", markersize=4.5)
        ax1.fill(angles, vals, color=MODE_META[mid]["color"], alpha=alpha_fill)

    ax1.set_title("生成层四维能力雷达图（盲评 0–100）", fontsize=11.8, fontweight="bold", pad=24, color="#0F172A")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False, fontsize=8.8)

    # 右图：四维得分 + 库外拒答防幻觉单项对比柱状图
    bar_dims = [
        ("faithfulness", "忠实度"),
        ("answer_relevancy", "切题度"),
        ("comprehensiveness", "多跳完整度"),
        ("citation_accuracy", "引用准确率"),
        ("_neg_faith", "库外拒答\n防幻觉"),
    ]
    x = np.arange(len(bar_dims))
    w = 0.20
    for idx, mid in enumerate(MODE_ORDER):
        ov = summary[mid]["overall"]
        neg_f = summary[mid]["by_category"].get("negative_reject", {}).get("faithfulness", 0.0)
        vals = [neg_f if k == "_neg_faith" else ov[k] for k, _ in bar_dims]
        offset = (idx - 1.5) * w
        bars = ax2.bar(x + offset, vals, width=w * 0.92, label=MODE_META[mid]["label"], color=MODE_META[mid]["color"], zorder=3, edgecolor="#FFFFFF", linewidth=0.6)
        for b, v in zip(bars, vals):
            y_bump = 1.6 if idx % 2 == 0 else 4.6
            ax2.text(b.get_x() + b.get_width() / 2, v + y_bump, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, color="#334155", fontweight="bold" if mid == "full" else "normal")

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in bar_dims], fontsize=9.6)
    ax2.set_ylim(0, 116)
    ax2.set_ylabel("盲评得分（0–100）", fontsize=10)
    ax2.set_title("回答质量细项 & 抗幻觉拒答得分对比", fontsize=11.8, fontweight="bold", pad=12, color="#0F172A")
    _style_ax(ax2)

    fig.suptitle("朝花夕拾 · 生成层回答质量评测（RAGAS + LightRAG 盲评标尺，24 题全集）", fontsize=13.5, fontweight="bold", y=0.99, color="#0F172A")
    fig.tight_layout(rect=[0, 0.09, 1, 0.94])
    out = CHARTS_DIR / "02_answer_quality.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_03_incremental_and_cache(data: dict[str, Any]) -> Path:
    inc = data["phase2_incremental"]
    cache = data["phase4_prompt_cache"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=220)

    # 左图：增量更新 vs 全量重建 Token 消耗对比
    labels = ["全量重建\n(25 篇基线)", "增量追加\n(+1 篇新笔记)", "脏修订回滚\n(改 1 篇旧笔记)", "精准删除\n(删 1 篇+清孤儿)"]
    tokens = [
        inc["full_rebuild_25_est"]["total_tokens"],
        inc["incremental_append_1"]["meter"]["total_tokens"],
        inc["incremental_edit_1"]["meter"]["total_tokens"],
        inc["surgical_delete_1"]["meter"]["total_tokens"],
    ]
    secs = [
        inc["full_rebuild_25_est"]["elapsed_ms"] / 1000.0,
        inc["incremental_append_1"]["elapsed_ms"] / 1000.0,
        inc["incremental_edit_1"]["elapsed_ms"] / 1000.0,
        inc["surgical_delete_1"]["elapsed_ms"] / 1000.0,
    ]
    colors = ["#94A3B8", "#0F766E", "#3B82F6", "#10B981"]
    x = np.arange(len(labels))
    bars = ax1.bar(x, tokens, width=0.52, color=colors, zorder=3, edgecolor="#FFFFFF")
    max_t = max(tokens) if tokens else 1
    for i, (b, t, s) in enumerate(zip(bars, tokens, secs)):
        if i == 0:
            ann = f"{t:,} tok\n({s:.1f}s)"
        elif i == 1:
            ann = f"{t:,} tok\n省 {inc['incremental_append_1']['token_saving_pct']}%\n({s:.1f}s)"
        elif i == 2:
            ann = f"{t:,} tok\n省 {inc['incremental_edit_1']['token_saving_pct']}%\n({s:.1f}s)"
        else:
            ann = f"0 tok\n省 100%\n({s*1000:.0f}ms)"
        ax1.text(b.get_x() + b.get_width() / 2, t + max_t * 0.025, ann, ha="center", va="bottom", fontsize=8.3, color="#0F172A", fontweight="bold" if i > 0 else "normal")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.2)
    ax1.set_ylim(0, max_t * 1.26)
    ax1.set_ylabel("消耗总 Token 数", fontsize=10)
    ax1.set_title("严格增量更新 vs 全量重建成本实测", fontsize=11.8, fontweight="bold", pad=12, color="#0F172A")
    _style_ax(ax1)

    # 右图：连续 6 轮对话 Prefix Caching 真实命中率曲线 + 堆叠柱
    turns = cache["turns"]
    tx = np.array([t["turn"] for t in turns])
    hit_toks = np.array([t["cache_hit_tokens"] for t in turns])
    miss_toks = np.array([t["cache_miss_tokens"] for t in turns])
    hit_rates = np.array([t["cache_hit_rate_pct"] for t in turns])

    ax2.bar(tx, hit_toks, width=0.48, label="Cache Hit Tokens (1 折计费)", color="#0F766E", alpha=0.82, zorder=3)
    ax2.bar(tx, miss_toks, width=0.48, bottom=hit_toks, label="Cache Miss Tokens (原价)", color="#CBD5E1", alpha=0.9, zorder=3)
    ax2.set_xticks(tx)
    ax2.set_xticklabels([f"第 {i} 轮" for i in tx], fontsize=9.5)
    ax2.set_ylabel("输入 Prompt Tokens", fontsize=10)
    ax2.set_ylim(0, max(hit_toks + miss_toks) * 1.28)
    _style_ax(ax2)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_color("#DC2626")
    ax2_r.plot(tx, hit_rates, color="#DC2626", marker="o", linewidth=2.3, markersize=6, label="前缀缓存命中率 (%)", zorder=5)
    for x_i, r_i in zip(tx, hit_rates):
        ax2_r.text(x_i, r_i + 3.8, f"{r_i:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#B91C1C")
    ax2_r.set_ylim(0, 112)
    ax2_r.set_ylabel("缓存命中率（%）", fontsize=10, color="#B91C1C")

    ax2.set_title(
        f"6 轮连续对话 DeepSeek 前缀缓存实测（2~6 轮均值 {cache['avg_cache_hit_rate_turn2_to_6_pct']}%）",
        fontsize=11.4,
        fontweight="bold",
        pad=12,
        color="#0F172A",
    )
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.2)

    fig.suptitle("朝花夕拾 · 增量维护效率 & 三明治 Prompt 前缀缓存保活实测", fontsize=13.5, fontweight="bold", y=0.99, color="#0F172A")
    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    out = CHARTS_DIR / "03_incremental_and_cache.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_04_local_scalability(data: dict[str, Any]) -> Path:
    sc = data["phase5_scalability"]
    vb = sc["vector_store"]
    gb = sc["graph_store"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=220)
    pill_box = {"boxstyle": "round,pad=0.18", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.88}

    # 左图：VectorStore 扩展性
    vx = np.arange(len(vb))
    vlabels = [f"{r['chunks']:,}\n({r['ram_mb']:.0f}MB)" if r["ram_mb"] >= 1 else f"{r['chunks']:,}\n({r['ram_mb']:.1f}MB)" for r in vb]
    vp50 = [r["p50_ms"] for r in vb]
    vp95 = [r["p95_ms"] for r in vb]
    vram = [r["ram_mb"] for r in vb]

    ax1.plot(vx, vp50, color="#0F766E", marker="o", linewidth=2.3, label="粗排 P50 延迟 (ms)", zorder=5)
    ax1.plot(vx, vp95, color="#F59E0B", marker="s", linewidth=2.0, linestyle="--", label="粗排 P95 延迟 (ms)", zorder=4)
    for xi, p50, p95 in zip(vx, vp50, vp95):
        ax1.annotate(f"{p95:.1f}ms", (xi, p95), textcoords="offset points", xytext=(0, 8), ha="center", va="bottom", fontsize=7.8, color="#B45309", bbox=pill_box)
        ax1.annotate(f"{p50:.1f}ms", (xi, p50), textcoords="offset points", xytext=(0, -14), ha="center", va="top", fontsize=7.8, color="#0F766E", fontweight="bold", bbox=pill_box)
    ax1.set_xticks(vx)
    ax1.set_xticklabels(vlabels, fontsize=8.8)
    ax1.set_xlabel("知识库切片规模（1024 维 float32 / 向量内存）", fontsize=9.8)
    ax1.set_ylabel("检索延迟（ms）", fontsize=10)
    ax1.set_ylim(-max(vp95) * 0.14, max(vp95) * 1.24)
    _style_ax(ax1)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.bar(vx, vram, width=0.38, color="#3B82F6", alpha=0.16, label="向量内存占用 (MB)")
    ax1_r.set_ylabel("内存占用（MB）", fontsize=10, color="#2563EB")
    ax1_r.set_ylim(-max(vram) * 0.14, max(vram) * 1.30)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.3)
    ax1.set_title("VectorStore 内存向量粗排扩展曲线（Top-20）", fontsize=11.6, fontweight="bold", pad=12, color="#0F172A")

    # 右图：GraphStore 2 跳 BFS 扩展性
    gx = np.arange(len(gb))
    glabels = [f"{r['nodes']:,}点\n{r['edges']:,}边" for r in gb]
    gp50 = [r["p50_ms"] for r in gb]
    gp95 = [r["p95_ms"] for r in gb]

    ax2.plot(gx, gp50, color="#0F766E", marker="o", linewidth=2.3, label="2-hop BFS P50 延迟 (ms)", zorder=5)
    ax2.plot(gx, gp95, color="#EF4444", marker="s", linewidth=2.0, linestyle="--", label="2-hop BFS P95 延迟 (ms)", zorder=4)
    for xi, p50, p95 in zip(gx, gp50, gp95):
        ax2.annotate(f"{p95:.2f}ms", (xi, p95), textcoords="offset points", xytext=(0, 8), ha="center", va="bottom", fontsize=7.8, color="#B91C1C", bbox=pill_box)
        ax2.annotate(f"{p50:.2f}ms", (xi, p50), textcoords="offset points", xytext=(0, -14), ha="center", va="top", fontsize=7.8, color="#0F766E", fontweight="bold", bbox=pill_box)
    ax2.set_xticks(gx)
    ax2.set_xticklabels(glabels, fontsize=8.8)
    ax2.set_xlabel("知识图谱规模（NetworkX MultiDiGraph）", fontsize=9.8)
    ax2.set_ylabel("子图检索延迟（ms）", fontsize=10)
    ax2.set_ylim(-max(gp95) * 0.14, max(gp95) * 1.24)
    _style_ax(ax2)
    ax2.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.5)
    ax2.set_title("GraphStore 内存图 2-Hop 子图检索扩展曲线", fontsize=11.6, fontweight="bold", pad=12, color="#0F172A")

    fig.suptitle("朝花夕拾 · 本地单机引擎扩展性压力测试（0-Token 离线实测，每档 50 次查询）", fontsize=13.5, fontweight="bold", y=0.99, color="#0F172A")
    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    out = CHARTS_DIR / "04_local_scalability.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def main() -> None:
    if not RAW_FILE.is_file():
        raise FileNotFoundError(f"未找到评测原始数据：{RAW_FILE}，请先运行 run_benchmark.py")
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(RAW_FILE.read_text(encoding="utf-8"))

    generated = [plot_04_local_scalability(data)]
    if "phase3_ablation" in data:
        generated.insert(0, plot_01_retrieval_ablation(data))
        generated.insert(1, plot_02_answer_quality(data))
    if "phase2_incremental" in data and "phase4_prompt_cache" in data:
        generated.insert(2, plot_03_incremental_and_cache(data))

    for p in generated:
        print(f"Generated chart: {p}")


if __name__ == "__main__":
    main()
