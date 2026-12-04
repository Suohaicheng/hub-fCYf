#!/usr/bin/env python
"""把散落的 MANIFEST / analysis / bench / transfer / sft_results 汇总成报告用的 markdown 表。

为什么要有这一步：报告里每个数字都必须是「脚本从产物里读出来」的，不能手抄。
手抄一定会出现：v1 抄 v2、1ep 混进 3ep、weighted F1 写成正类 F1（这次审计的第一个坑）。
所以表格全部由本脚本生成，人只负责写"机制解释"。

输出：
    experiments/v2/tables.md        全部表格（可直接粘进 REPORT_FULL.md）
    experiments/v2/report_data.json 机器可读汇总
    outputs/figures/v2_*.png        从各 run 的 fig/ 拷到统一目录
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
V1 = ROOT / "experiments" / "v1"
V2 = ROOT / "experiments" / "v2"
FIG = ROOT / "outputs" / "figures"


def load_json(p: Path, default=None):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def manifests(root: Path):
    out = {}
    for p in sorted(root.glob("runs/*/MANIFEST.json")):
        m = load_json(p, {})
        if isinstance(m, dict) and m.get("run_id"):
            out[m["run_id"]] = m
    return out


def fmt(v, n=4):
    return "—" if v is None else f"{v:.{n}f}"


def pct(v, n=2):
    return "—" if v is None else f"{v * 100:.{n}f}"


def main():
    v1 = manifests(V1)
    v2 = manifests(V2)
    plan = load_json(V2 / "plan.json", {}) or {}
    dc = load_json(V1 / "dataset_compare.json", {}) or {}

    analysis_dir = V2 / "runs" / "analysis-final"
    if not (analysis_dir / "models.json").exists():
        analysis_dir = V2 / "runs" / "analysis"
    analysis = load_json(analysis_dir / "models.json", {}) or {}
    models = {m["label"]: m for m in analysis.get("models", [])}
    pairs = analysis.get("pairs", []) or []

    # ckpt 路径 → run_id，用来把 analysis 的行对回 MANIFEST
    run_of_ckpt = {}
    for rid, m in {**v1, **v2}.items():
        run_of_ckpt[Path((m.get("outdir") or "")).as_posix()] = rid

    def analysis_of(rid):
        for m in models.values():
            if Path(m["ckpt"]).parent.parent.name == rid:
                return m
        return None

    L = []
    A = L.append

    # ---------------------------------------------------------------- 0 口径
    A("# v2 汇总表（脚本生成，勿手改）\n")
    A("> 数据源：experiments/v1|v2/runs/*/MANIFEST.json、analysis/models.json、bench.json、transfer.json、sft_results.json。")
    A("> 生成命令：python experiments/v2/report_gen.py\n")

    # ---------------------------------------------------------------- 1 覆盖率与基线
    A("## 1. 各验证集规模与多数类基线\n")
    A("| 数据集 | n | 正例率 | 多数类基线 ACC | 备注 |")
    A("|---|---:|---:|---:|---|")
    for d, name in (("afqmc", "AFQMC"), ("lcqmc", "LCQMC"), ("bq_corpus", "BQ Corpus")):
        p = ROOT / "data" / d / "validation.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        pr = sum(int(r["label"]) for r in rows) / len(rows)
        A(f"| {name} | {len(rows)} | {pct(pr)}% | {pct(max(pr, 1 - pr))}% | "
          f"{'31:69 不均衡' if pr < 0.45 else '50:50 均衡'} |")
    A("")

    # ---------------------------------------------------------------- 2 四种路线总表
    A("## 2. 四路线统一表（**分口径**，不混 epoch）\n")
    A("### 2.1 3 epoch 口径（AFQMC val 4,316）\n")
    A("| 方法 | ACC | F1(weighted) | F1(正例) | AUC | 阈值 | 备注 |")
    A("|---|---:|---:|---:|---:|---:|---|")
    order = ["BiEncoder cosine 3ep", "Triplet 3ep seed42", "CrossEncoder 3ep seed42",
             "BiEncoder 12L 3ep", "课程式难负例 3ep(1+2)", "在线难负例 3ep", "SimCSE 3ep"]
    for lab in order:
        m = models.get(lab)
        if not m:
            continue
        b = m["best"]
        A(f"| {lab} | {fmt(b['acc'])} | {fmt(b['f1_w'])} | {fmt(b['f1_pos'])} | "
          f"{fmt(b['auc'])} | {b['threshold']:.2f} | {m.get('note') or ''} |")
    sft5 = load_json(ROOT / "outputs" / "logs" / "sft_results.json", {}) or {}
    if sft5:
        A(f"| Qwen2-0.5B LoRA 5K 3ep | {fmt(sft5.get('accuracy'))} | {fmt(sft5.get('f1_weighted'))} | "
          f"{fmt(sft5.get('f1_pos'))} | — | — | n={sft5.get('n_samples')}, parse_fail={sft5.get('parse_fail')} |")
    api = load_json(V1 / "runs" / "llm-compare-deepseek" / "llm_compare_results.json", {}) or {}
    apici = load_json(V2 / "api30_ci.json", {}) or {}
    if api:
        mm = api.get("metrics", {})
        ci = apici.get("acc_ci") or [float("nan"), float("nan")]
        A(f"| DeepSeek API zero-shot | {fmt(mm.get('accuracy'))} | — | {fmt(mm.get('f1_pos'))} | — | — | "
          f"n={api.get('n_samples')}, n_fail={mm.get('n_fail')}, ACC 95%CI "
          f"[{ci[0]:.3f},{ci[1]:.3f}]，仅 {apici.get('pred_pos')} 条判正（CI 极宽） |")
    A("")

    A("### 2.2 1 epoch 口径（AFQMC val 4,316）\n")
    A("| 方法 | ACC | F1(weighted) | F1(正例) | AUC | 阈值 | 备注 |")
    A("|---|---:|---:|---:|---:|---:|---|")
    for lab in ["BiEncoder cosine 1ep", "BiEncoder triplet 1ep", "CrossEncoder 1ep",
                "冻结BERT+投影头 1ep", "max_len32 1ep", "bs64 1ep"]:
        m = models.get(lab)
        if not m:
            continue
        b = m["best"]
        A(f"| {lab} | {fmt(b['acc'])} | {fmt(b['f1_w'])} | {fmt(b['f1_pos'])} | "
          f"{fmt(b['auc'])} | {b['threshold']:.2f} | {m.get('note') or ''} |")
    qwen0 = load_json(V2 / "runs" / "eval-qwen0-200" / "sft_results.json", {}) or {}
    if qwen0:
        A(f"| Qwen2-0.5B zero-shot（本地） | {fmt(qwen0.get('accuracy'))} | {fmt(qwen0.get('f1_weighted'))} | "
          f"{fmt(qwen0.get('f1_pos'))} | — | — | n={qwen0.get('n_samples')}, parse_fail={qwen0.get('parse_fail')} |")
    A("")

    # ---------------------------------------------------------------- 3 seed
    A("## 3. B1 三种方法的 seed 方差（3ep）\n")
    seed_runs = {
        "BiEncoder cosine": ["ablation-epochs-3", "b1-cos-s123", "b1-cos-s2024"],
        "BiEncoder triplet": ["b1-tri-s42", "b1-tri-s123", "b1-tri-s2024"],
        "CrossEncoder": ["b1-ce-s42", "b1-ce-s123", "b1-ce-s2024"],
    }
    A("> 最后两列是**统一口径**：都用 analyze.py 在 val 上重搜阈值（weighted-F1 最优）后的数字；"
      "「默认判据」= 不调阈值时（BiEncoder 用余弦 0.5，CrossEncoder 用 argmax=softmax 0.5）。\n")
    A("| 方法 | seed | best_val_acc | best_val_f1 | F1(正例)@重搜阈值 | AUC | ACC@默认判据 |")
    A("|---|---:|---:|---:|---:|---:|---:|")
    summary = {}
    for name, rids in seed_runs.items():
        accs, f1ps, daccs = [], [], []
        for seed, rid in zip(("42", "123", "2024"), rids):
            m = v2.get(rid) or v1.get(rid)
            an = analysis_of(rid)
            acc = (m or {}).get("metrics_all", {}).get("best_val_acc") if m else None
            f1 = (m or {}).get("metrics_all", {}).get("best_val_f1") if m else None
            f1p = an["best"]["f1_pos"] if an else None
            auc = an["best"]["auc"] if an else None
            dacc = (an.get("default") or {}).get("acc") if an else None
            if acc is not None:
                accs.append(acc)
            if f1p is not None:
                f1ps.append(f1p)
            if dacc is not None:
                daccs.append(dacc)
            A(f"| {name} | {seed} | {fmt(acc)} | {fmt(f1)} | {fmt(f1p)} | {fmt(auc)} | {fmt(dacc)} |")
        import statistics as st
        if len(accs) > 1:
            summary[name] = {
                "acc_mean": st.mean(accs), "acc_std": st.stdev(accs),
                "f1p_mean": st.mean(f1ps) if f1ps else None,
                "f1p_std": st.stdev(f1ps) if len(f1ps) > 1 else None,
                "dacc_mean": st.mean(daccs) if daccs else None,
                "acc_range": max(accs) - min(accs),
            }
    A("")
    A("| 方法 | ACC mean±std | 极差 | F1(正例) mean±std | ACC@默认判据 mean | 解读 |")
    A("|---|---:|---:|---:|---:|---|")
    for name, s in summary.items():
        A(f"| {name} | {s['acc_mean']:.4f} ± {s['acc_std']:.4f} | {s['acc_range']:.4f} | "
          f"{(s['f1p_mean'] or 0):.4f} ± {(s['f1p_std'] or 0):.4f} | "
          f"{fmt(s.get('dacc_mean'))} | "
          f"{'seed 波动已接近方法间差距' if s['acc_std'] > 0.005 else 'seed 波动小于方法间差距'} |")
    A("")

    # ---------------------------------------------------------------- 4 超参
    A("## 4. C1–C4 超参单变量（全部 1ep）\n")
    A("| 维度 | 取值 | ACC | F1(weighted) | F1(正例) | AUC | run |")
    A("|---|---|---:|---:|---:|---:|---|")
    groups = {
        "max_length": [("64 (基线)", "baseline-e1"), ("32", "c1-len32"), ("128", "c1-len128")],
        "batch_size": [("32 (基线)", "baseline-e1"), ("16", "c2-bs16"), ("64", "c2-bs64")],
        "lr": [("2e-5 (基线)", "baseline-e1"), ("1e-5", "c3-lr1e-5"), ("5e-5", "c3-lr5e-5")],
        "训练集比例": [("100%", "baseline-e1"), ("50%", "c4-n50"), ("25%", "c4-n25")],
    }
    for dim, items in groups.items():
        for val, rid in items:
            m = v2.get(rid) or v1.get(rid)
            an = analysis_of(rid)
            if not m:
                continue
            v = m.get("metrics_all", {})
            A(f"| {dim} | {val} | {fmt(v.get('best_val_acc'))} | {fmt(v.get('best_val_f1'))} | "
              f"{fmt(an['best']['f1_pos']) if an else '—'} | {fmt(an['best']['auc']) if an else '—'} | {rid} |")
    A("")

    # ---------------------------------------------------------------- 5 层数×epoch
    A("## 5. 层数 × epoch 交叉（AFQMC）\n")
    A("| 层数 | 1ep | 3ep | 5ep | 备注 |")
    A("|---|---:|---:|---:|---|")
    cells = {
        4: ["baseline-e1", "ablation-epochs-3", "ablation-epochs-5"],
        8: ["ablation-num_hidden_layers-8", "h1-8l-3ep", None],
        12: ["ablation-num_hidden_layers-12", "a3-12l-3ep", "layers12-e5-b16"],
    }
    for layer, rids in cells.items():
        vals = []
        for rid in rids:
            m = (v2.get(rid) or v1.get(rid)) if rid else None
            vals.append(fmt(m["metrics_all"].get("best_val_acc")) if m else "—")
        note = "12L@5ep 是 batch16（多变量）" if layer == 12 else ""
        A(f"| {layer} 层 | {vals[0]} | {vals[1]} | {vals[2]} | {note} |")
    A("")
    A("| run | ACC | F1(正例) | AUC | 每 epoch 秒 |")
    A("|---|---:|---:|---:|---:|")
    for rid in ["baseline-e1", "ablation-epochs-3", "ablation-num_hidden_layers-8", "h1-8l-3ep",
                "ablation-num_hidden_layers-12", "a3-12l-3ep", "layers12-e5-b16"]:
        m = v2.get(rid) or v1.get(rid)
        if not m:
            continue
        an = analysis_of(rid)
        ep = m.get("epochs") or []
        per_ep = (sum(e.get("elapsed_s", 0) for e in ep) / len(ep)) if ep else None
        A(f"| {rid} | {fmt(m['metrics_all'].get('best_val_acc'))} | "
          f"{fmt(an['best']['f1_pos']) if an else '—'} | {fmt(an['best']['auc']) if an else '—'} | "
          f"{fmt(per_ep, 0)} |")
    A("")

    # ---------------------------------------------------------------- 6 难负例/对比
    A("## 6. 难负例与对比学习（同一评估集 AFQMC）\n")
    A("| 配置 | epoch | ACC | F1(正例) | AUC | 训练耗时 | 对照 |")
    A("|---|---:|---:|---:|---:|---:|---|")
    for lab, rid, ref in [("随机负例（基线）", "baseline-e1", "—"),
                          ("离线难负例（一次性）", "ablation-neg-hard", "v1 H2"),
                          ("离线难负例 1ep+再到难负例 2ep（课程式）", "d1-curriculum-2ep", "D1"),
                          ("在线最难负例（batch_hard）3ep", "d2-batchhard-3ep", "D2"),
                          ("SimCSE（无监督）3ep", "d3-simcse-3ep", "D3"),
                          ("cosine 3ep（对照）", "ablation-epochs-3", "—")]:
        m = (v2.get(rid) or v1.get(rid))
        an = analysis_of(rid)
        if not m:
            continue
        ep = m.get("epochs") or []
        A(f"| {lab} | {len(ep)} | {fmt(m['metrics_all'].get('best_val_acc'))} | "
          f"{fmt(an['best']['f1_pos']) if an else '—'} | {fmt(an['best']['auc']) if an else '—'} | "
          f"{m.get('elapsed_s'):.0f}s | {ref} |")
    A("")

    # ---------------------------------------------------------------- 7 显著性
    A("## 7. B4/H6 配对 bootstrap：差值是否显著（AFQMC val，1000 次重采样）\n")
    A("| 对比（B − A） | ΔACC [95%CI] | ΔF1(正例) [95%CI] | P(Δ≤0) | 结论 |")
    A("|---|---:|---:|---:|---|")
    for p in pairs:
        d_acc, d_f1 = p["delta_acc"], p["delta_f1_pos"]
        sig = "显著" if (d_f1["lo"] > 0 or d_f1["hi"] < 0) else "**不显著（CI 跨 0）**"
        A(f"| {p['label']} | {d_acc['mean']:+.4f} [{d_acc['lo']:+.4f},{d_acc['hi']:+.4f}] | "
          f"{d_f1['mean']:+.4f} [{d_f1['lo']:+.4f},{d_f1['hi']:+.4f}] | {d_f1['p_le_0']:.3f} | {sig} |")
    A("")

    # ---------------------------------------------------------------- 8 阈值与校准
    A("## 8. B2/B3 阈值敏感性、校准、阈值迁移\n")
    A("| 模型 | 最优阈值 | 最优阈值(原始余弦) | F1w@最优 | ACC@最优 | F1w@默认判据 | 阈值迁移ACC | ECE | 平台宽度(F1w≥99%最优) |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for m in models.values():
        b = m["best"]
        dflt = m.get("default") or {}
        at_half = dflt.get("f1_w")
        # 平台宽度：F1w ≥ 0.99*best 的阈值区间
        thr_lo, thr_hi = None, None
        for pt in m["curve"]:
            if pt["f1_w"] >= b["f1_w"] * 0.99:
                if thr_lo is None:
                    thr_lo = pt["t"]
                thr_hi = pt["t"]
        width = (thr_hi - thr_lo) if thr_lo is not None else None
        raw = b.get("threshold_raw_cosine")
        A(f"| {m['label']} | {b['threshold']:.2f} | {(('%.2f' % raw) if raw is not None else '—')} | "
          f"{fmt(b['f1_w'])} | {fmt(b['acc'])} | {fmt(at_half)} | "
          f"{fmt(m['transfer_threshold']['acc_mean'])} | {m['calib']['ece']:.3f} | "
          f"{('%.2f' % width) if width is not None else '—'} |")
    A("")

    # ---------------------------------------------------------------- 9 工程
    A("## 9. F1–F4 工程指标\n")
    bench = None
    for d in ("bench-f1f2f4", "bench-f3-cascade"):
        b = load_json(V2 / "runs" / d / "bench.json")
        if b:
            bench = {**(bench or {}), **b}
    if bench:
        f2 = bench.get("f2_params") or {}
        if f2:
            A("| 模型 | 参数量 |")
            A("|---|---:|")
            for r in f2.get("models", []):
                A(f"| {r['model']} | {r['params'] / 1e6:.2f}M |")
            lora = f2.get("lora") or {}
            if lora.get("params"):
                A(f"| LoRA adapter（r=8） | {lora['params'] / 1e6:.2f}M"
                  f"{'（占 base ' + str(lora.get('ratio_pct')) + '%）' if lora.get('ratio_pct') else ''} |")
            A("")
        f1 = bench.get("f1_latency") or {}
        if f1:
            A("| 场景（batch=1） | P50 | P99 | 均值 | n |")
            A("|---|---:|---:|---:|---:|")
            for k, v in (f1.get("stats") or {}).items():
                A(f"| {k} | {v['p50_ms']:.2f} ms | {v['p99_ms']:.2f} ms | {v['mean_ms']:.2f} ms | {v['n']} |")
            A("")
        f3 = bench.get("f3_cascade") or {}
        if f3:
            A(f"检索池：{f3['n_docs']} 个候选句，{f3['n_queries']} 条 query。\n")
            A("| K | Recall@K | 端到端 ACC | 端到端 F1w | 端到端 F1(正例) |")
            A("|---:|---:|---:|---:|---:|")
            for k, v in (f3.get("cascade") or {}).items():
                A(f"| {k} | {fmt(v['recall_at_k'])} | {fmt(v['acc'])} | {fmt(v['f1_w'])} | {fmt(v['f1_pos'])} |")
            A(f"\n单阶段 CrossEncoder（真实配对，阈值重搜）：ACC {fmt(f3['single_stage_ce']['acc'])}、"
              f"F1w {fmt(f3['single_stage_ce']['f1_w'])}；MRR@10 {fmt(f3['mrr10'])}、NDCG@10 {fmt(f3['ndcg10'])}。\n")
        f4 = bench.get("f4_faiss") or {}
        if f4:
            A(f"FAISS：available={f4.get('faiss_available')}, Top-5 与 numpy 暴力一致={f4.get('top5_identical')}, "
              f"向量 L2 范数 ∈ [{f4.get('norm_min'):.6f}, {f4.get('norm_max'):.6f}]。\n")

    # ---------------------------------------------------------------- 10 跨域
    A("## 10. G1/G2 跨数据集迁移\n")
    A("| 设置 | 目标集 | ACC | 多数类基线 | F1(正例) | AUC | 阈值来源 |")
    A("|---|---|---:|---:|---:|---:|---|")
    for d in ("g1-afqmc1ep-lcqmc", "g1-afqmc3ep-lcqmc"):
        t = load_json(V2 / "runs" / d / "transfer.json")
        if not t:
            continue
        for key, thr_src in (("retuned", "目标域重搜"), ("source_threshold_kept", "沿用源域阈值")):
            if key not in t:
                continue
            m = t[key]
            A(f"| {t.get('label')} | {t['target_data']} | {fmt(m['accuracy'])} | {fmt(m['majority_base'])} | "
              f"{fmt(m['f1_pos'])} | {fmt(m['auc'])} | {thr_src}（{m['threshold']:.2f}） |")
    tr = dc.get("transfer") or {}
    if tr:
        A(f"| AFQMC 1ep→LCQMC（v1 dataset_compare） | lcqmc | {fmt(tr['accuracy'])} | {fmt(tr['majority_base'])} | "
          f"{fmt(tr['f1_pos'])} | {fmt(tr['auc'])} | 源域阈值 {tr['source_threshold']:.2f} |")
    A("")

    # ---------------------------------------------------------------- 11 LLM
    A("## 11. E 路线：LLM zero-shot / SFT（parse_fail 必须报）\n")
    A("| 配置 | n | ACC | F1w | F1(正例) | parse_fail | 备注 |")
    A("|---|---:|---:|---:|---:|---:|---|")
    for rid, note in (("eval-qwen0-200", "本地 Qwen2-0.5B zero-shot"),
                      ("eval-sft5k-500b", "LoRA 5K 3ep（500 条重评）"),
                      ("eval-sft1k-500b", "LoRA 1K 1ep（500 条重评）"),
                      ("eval-sft100b", "LoRA 100 条 1ep（200 条评估）"),
                      ("eval-sft500b", "LoRA 500 条 1ep（200 条评估）")):
        s = load_json(V2 / "runs" / rid / "sft_results.json")
        if not s:
            continue
        A(f"| {note} | {s.get('n_samples')} | {fmt(s.get('accuracy'))} | {fmt(s.get('f1_weighted'))} | "
          f"{fmt(s.get('f1_pos'))} | {s.get('parse_fail')} | {rid} |")
    s1k = load_json(V1 / "runs" / "eval-sft" / "sft_results.json")
    if s1k:
        A(f"| LoRA 1K 1ep（v1，100 条） | {s1k.get('n_samples')} | {fmt(s1k.get('accuracy'))} | "
          f"{fmt(s1k.get('f1_weighted'))} | {fmt(s1k.get('f1_pos'))} | {s1k.get('parse_fail')} | eval-sft |")
    A("")

    # ---------------------------------------------------------------- 12 运行台账
    A("## 12. v2 run 台账（状态 / 耗时）\n")
    A("| run | status | 耗时 | 主指标 | 备注 |")
    A("|---|---|---:|---|---|")
    addendum = load_json(V2 / "plan_addendum.json", {}) or {}
    for item in list(plan.get("runs", [])) + list(addendum.get("runs", [])):
        rid = item["run_id"]
        m = v2.get(rid)
        if not m:
            A(f"| {rid} | 未跑/进行中 | — | — | {item.get('note', '')[:40]} |")
            continue
        prim = (m.get("metrics") or {}).get("value")
        key = (m.get("metrics") or {}).get("key")
        A(f"| {rid} | {m.get('status')} | {m.get('elapsed_s')}s | {key}={fmt(prim)} | {item.get('note', '')[:40]} |")
    A("")

    text = "\n".join(L)
    (V2 / "tables.md").write_text(text, encoding="utf-8")
    (V2 / "report_data.json").write_text(json.dumps({
        "seed_summary": summary, "n_models": len(models), "n_pairs": len(pairs),
        "analysis_dir": str(analysis_dir),
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    # 图统一拷到 outputs/figures/v2_*.png
    FIG.mkdir(parents=True, exist_ok=True)
    copied = []
    for src in list(analysis_dir.glob("fig/*.png")) + list((V2 / "runs" / "bench-f3-cascade" / "fig").glob("*.png")) \
            + list((V2 / "runs" / "bench-f1f2f4" / "fig").glob("*.png")):
        dst = FIG / src.name
        shutil.copy2(src, dst)
        copied.append(dst.name)
    print(f"tables.md: {len(text)} chars, {len(models)} models, {len(pairs)} pairs")
    print("figures copied:", ", ".join(sorted(set(copied))) or "(none)")


if __name__ == "__main__":
    main()
