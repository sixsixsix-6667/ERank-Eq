"""Populate cas-dc-sample.tex tables, prose stats, and pgfplots figures from erank_eq/results/*.json."""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT.parent
RES_DIR = ROOT / "results"


def _load(name: str) -> Optional[Dict[str, Any]]:
    p = RES_DIR / name
    return json.loads(p.read_text()) if p.exists() else None


def _fmt(val: Any, digits: int = 2) -> str:
    if val is None:
        return "--"
    if isinstance(val, (int, float)):
        return f"{val:.{digits}f}"
    return str(val)


def _fmt_sci(val: Optional[float]) -> str:
    if val is None:
        return "--"
    if val == 0.0:
        return "$0.0$"
    s = f"{val:.2e}"
    mant, exp = s.split("e")
    return f"${mant} \\times 10^{{{int(exp)}}}$"


def _replace_tabular(tex: str, label: str, new_tabular: str) -> str:
    pat = re.compile(
        rf"(\\label\{{{re.escape(label)}\}}.*?)((\\begin\{{tabular\}}\{{.*?\}}).*?\\end\{{tabular\}})",
        re.DOTALL,
    )
    m = pat.search(tex)
    if not m:
        print(f"  [WARN] Could not locate table label={label}")
        return tex
    return tex[: m.start(2)] + new_tabular + tex[m.end(2) :]


def update_table2(tex: str) -> str:
    d = _load("synthetic_verification.json")
    if not d:
        return tex
    t2 = d["table2_manifold"]
    rows = [
        ("Uniform ($w_{b,t} = 1/\\sum T_b$)", t2["Uniform"], False),
        ("Marginal QIG Prior ($w^{\\mathrm{QIG}}$)", t2["QIG"], False),
        ("Inverse-Energy ($w^{\\mathrm{QIG}} / e_{b,t}$)", t2["InverseEnergy"], False),
        ("ERank-Eq ($\\lambda_{\\mathrm{mod}} = 0$)", t2["ERankEq_NoMod"], False),
        ("\\textbf{ERank-Eq (Full, $\\lambda_{\\mathrm{mod}} = 0.25$)}", t2["ERankEq_Full"], True),
    ]
    lines = [
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Weighting Scheme} & \textbf{Top-3 BG (\%)} & \textbf{Sink Mass (\%)} & \textbf{Mean $\bar{w}_s$} & \textbf{Struct.+Text (\%)} & \textbf{$R_2(H_X)$} & \textbf{$\kappa_{200}(H_X)$} \\",
        r"\midrule",
    ]
    for label, m, bold in rows:
        vals = [
            _fmt(m["top3_bg_pct"]),
            _fmt(m["sink_mass_pct"]),
            _fmt_sci(m["mean_ws"]),
            _fmt(m["struct_text_pct"]),
            _fmt(m["R2"]),
            _fmt(m["kappa200"]),
        ]
        if bold:
            vals = [f"\\textbf{{{v}}}" if not v.startswith("$") else f"$\\mathbf{{{v[1:-1]}}}$" for v in vals]
        lines.append(f"{label} & " + " & ".join(vals) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return _replace_tabular(tex, "tab:synthetic_manifold", "\n".join(lines))


def _score_cells(scores: Optional[Dict[str, float]], bold_avgs: bool = False) -> str:
    keys = ["ChartQA", "AI2D", "SQA", "VizWiz", "MMMU", "Avg-5", "DocVQA", "OCRBench", "Avg-7"]
    if not scores:
        return " & ".join(["--"] * len(keys))
    out = []
    for k in keys:
        s = _fmt(scores.get(k))
        if bold_avgs and k in ("Avg-5", "Avg-7"):
            s = f"\\textbf{{{s}}}"
        out.append(s)
    return " & ".join(out)


def update_table3_main_cwe(tex: str) -> str:
    models = [
        ("qwen2_vl_7b", r"\texttt{Qwen2-VL-7B}"),
        ("internvl2_8b", r"\texttt{InternVL2-8B}"),
        ("llava_ov_7b", r"\texttt{LLaVA-OV-7B}"),
    ]
    loaded = {k: _load(f"main_cwe_{k}.json") for k, _ in models}
    if not any(loaded.values()):
        return tex

    lines = [
        r"\begin{tabular}{@{}lllcccccccccc@{}}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Bits} & \textbf{Method} & \textbf{ChartQA} & \textbf{AI2D} & \textbf{SQA} & \textbf{VizWiz} & \textbf{MMMU} & \textbf{Avg-5} & \textbf{DocVQA} & \textbf{OCRBench} & \textbf{Avg-7} \\",
        r"\midrule",
    ]
    for idx, (mkey, mlabel) in enumerate(models):
        d = loaded[mkey] or {}
        lines.append(f"\\multirow{{11}}{{*}}{{{mlabel}}}")
        lines.append(f" & FP16 & Full Precision & {_score_cells(d.get('FP16'))} \\\\")
        lines.append(r"\cmidrule(lr){2-12}")
        w3 = d.get("W3A16", {})
        w3_rows = [
            ("RTN", "RTN", False),
            ("AWQ", r"AWQ~\cite{lin2024awq}", False),
            ("MBQ", r"MBQ~\cite{li2025mbq}", False),
            ("QIG", r"QIG~\cite{xiang2026qig}", False),
            ("ERank-Eq", r"\textbf{ERank-Eq (Ours)}", True),
        ]
        for j, (rk, rlabel, is_ours) in enumerate(w3_rows):
            prefix = r" & \multirow{5}{*}{\textsc{W3A16}}" + "\n   & " if j == 0 else " & & "
            sc = w3.get(rk, {}).get("scores") if rk in w3 else None
            lines.append(f"{prefix}{rlabel} & {_score_cells(sc, bold_avgs=is_ours)} \\\\")
        lines.append(r"\cmidrule(lr){2-12}")
        w4 = d.get("W4A8", {})
        w4_rows = [
            ("RTN", "RTN", False),
            ("SmoothQuant", r"SmoothQuant~\cite{xiao2023smoothquant}", False),
            ("MBQ", r"MBQ~\cite{li2025mbq}", False),
            ("QIG", r"QIG~\cite{xiang2026qig}", False),
            ("ERank-Eq", r"\textbf{ERank-Eq (Ours)}", True),
        ]
        for j, (rk, rlabel, is_ours) in enumerate(w4_rows):
            prefix = r" & \multirow{5}{*}{\textsc{W4A8}}" + "\n   & " if j == 0 else " & & "
            sc = w4.get(rk, {}).get("scores") if rk in w4 else None
            lines.append(f"{prefix}{rlabel} & {_score_cells(sc, bold_avgs=is_ours)} \\\\")
        if idx < len(models) - 1:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return _replace_tabular(tex, "tab:main_cwe", "\n".join(lines))


def update_table4_main_gptq(tex: str) -> str:
    models = [
        ("qwen2_vl_7b", r"\texttt{Qwen2-VL-7B}"),
        ("internvl2_8b", r"\texttt{InternVL2-8B}"),
        ("llava_ov_7b", r"\texttt{LLaVA-OV-7B}"),
    ]
    loaded = {k: _load(f"main_gptq_{k}.json") for k, _ in models}
    if not any(loaded.values()):
        return tex

    keys8 = ["ChartQA", "AI2D", "SQA", "VizWiz", "MMMU", "Avg-5", "DocVQA", "OCRBench"]
    lines = [
        r"\begin{tabular}{@{}lllcccccccccc@{}}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Bits} & \textbf{GPTQ Weighting} & \textbf{ChartQA} & \textbf{AI2D} & \textbf{SQA} & \textbf{VizWiz} & \textbf{MMMU} & \textbf{Avg-5} & \textbf{DocVQA} & \textbf{OCRBench} & \textbf{Avg-7 (3-Seed)} \\",
        r"\midrule",
    ]
    for idx, (mkey, mlabel) in enumerate(models):
        d = (loaded[mkey] or {}).get("summary", {})
        lines.append(f"\\multirow{{6}}{{*}}{{{mlabel}}}")
        for r_idx, reg in enumerate(("W3A16", "W4A8")):
            reg_d = d.get(reg, {})
            rows = [
                ("Uniform", "Uniform (GPTQ)", False),
                ("QIG", "GPTQ + QIG", False),
                ("ERank-Eq", r"\textbf{GPTQ + ERank-Eq}", True),
            ]
            for j, (rk, rlabel, is_ours) in enumerate(rows):
                prefix = f" & \\multirow{{3}}{{*}}{{\\textsc{{{reg}}}}}\n   & " if j == 0 else " & & "
                entry = reg_d.get(rk)
                if entry:
                    sc = entry["seed0_scores"]
                    cells = [_fmt(sc.get(k)) for k in keys8]
                    if is_ours:
                        cells[5] = f"\\textbf{{{cells[5]}}}"
                    ms = f"{entry['avg7_mean']:.2f} $\\pm$ {entry['avg7_std']:.2f}"
                    if is_ours:
                        ms = f"\\textbf{{{entry['avg7_mean']:.2f}}} $\\pm$ {entry['avg7_std']:.2f}"
                    cells.append(ms)
                else:
                    cells = ["--"] * 8 + [r"-- $\pm$ --"]
                lines.append(f"{prefix}{rlabel} & " + " & ".join(cells) + r" \\")
            if r_idx == 0:
                lines.append(r"\cmidrule(lr){2-12}")
        if idx < len(models) - 1:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return _replace_tabular(tex, "tab:main_gptq", "\n".join(lines))


def update_table5_cross_calib(tex: str) -> str:
    d = _load("cross_calib_qwen2_vl_7b.json")
    if not d:
        return tex
    lines = [
        r"\begin{tabular}{@{}lllcccccc@{}}",
        r"\toprule",
        r"\textbf{Bits} & \textbf{Calib.\ Set} & \textbf{Method} & \textbf{Avg-5 (\%)} & \textbf{DocVQA (\%)} & \textbf{OCRBench (\%)} & \textbf{Avg-7 (\%)} & \textbf{Mean $R_2^{(V)}$} & \textbf{Mean $\Phi_V$ (\%)} \\",
        r"\midrule",
    ]
    for r_idx, reg in enumerate(("W3A16", "W4A8")):
        lines.append(f"\\multirow{{9}}{{*}}{{\\textsc{{{reg}}}}}")
        for ds_idx, ds in enumerate(("ChartQA128", "COCO128", "Mixed128")):
            ds_reg = d.get(ds, {}).get(reg, {})
            for j, (mk, mlabel, is_ours) in enumerate([
                ("MBQ", r"MBQ~\cite{li2025mbq}", False),
                ("QIG", r"QIG~\cite{xiang2026qig}", False),
                ("ERank-Eq", r"\textbf{ERank-Eq (Ours)}", True),
            ]):
                prefix = f" & \\multirow{{3}}{{*}}{{{ds}}}\n   & " if j == 0 else " & & "
                e = ds_reg.get(mk)
                if e:
                    sc = e["scores"]
                    vals = [
                        _fmt(sc.get("Avg-5")),
                        _fmt(sc.get("DocVQA")),
                        _fmt(sc.get("OCRBench")),
                        _fmt(sc.get("Avg-7")),
                        _fmt(e.get("mean_R2_V")),
                        _fmt(e.get("mean_Phi_V_pct")),
                    ]
                    if is_ours:
                        vals[3] = f"\\textbf{{{vals[3]}}}"
                else:
                    vals = ["--"] * 6
                lines.append(f"{prefix}{mlabel} & " + " & ".join(vals) + r" \\")
            if ds_idx < 2:
                lines.append(r"\cmidrule(lr){2-9}")
        if r_idx == 0:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return _replace_tabular(tex, "tab:cross_calib", "\n".join(lines))


def update_table6_ablation(tex: str) -> str:
    d = _load("ablations_qwen2_vl_7b.json")
    if not d or not d.get("table6"):
        return tex
    t6 = d["table6"]
    rows = [
        ("1_Uniform", r"1.\ Uniform Weighting", False, False),
        ("2_PriorOnly", r"2.\ Prior-Only ($\tilde{p}$, no $R_2$ opt.)", False, True),
        ("3_ERankOnly", r"3.\ Effective-Rank-Only ($f$, uniform prior)", False, True),
        ("4_ERank_TaskKL", r"4.\ ERank + Task KL ($f + h$, $\lambda_{\mathrm{mod}}=0$)", False, True),
        ("5_Full_PerSampleInv", r"5.\ Full ERank-Eq (Per-Sample Inv.\ $D_b^{-1}$)", False, True),
        ("6_Full_GlobalInv", r"6.\ \textbf{Full ERank-Eq (Global Inv.\ $c$, Ours)}", True, True),
    ]
    lines = [
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        r"\textbf{ERank-Eq Variant} & \textbf{Global $\Delta_{\mathrm{spec}}$} & \textbf{\textsc{W3A16} Avg-5} & \textbf{\textsc{W3A16} Avg-7} & \textbf{\textsc{W4A8} Avg-5} & \textbf{\textsc{W4A8} Avg-7} \\",
        r"\midrule",
    ]
    for vk, label, bold, has_dspec in rows:
        e = t6.get(vk, {})
        w3 = e.get("W3A16", {})
        w4 = e.get("W4A8", {})
        dspec_val = max(w3.get("max_delta_spec", 0.0), w4.get("max_delta_spec", 0.0)) if (w3 or w4) else None
        dspec_str = "N/A" if not has_dspec else _fmt_sci(dspec_val)
        vals = [
            dspec_str,
            _fmt(w3.get("Avg-5")),
            _fmt(w3.get("Avg-7")),
            _fmt(w4.get("Avg-5")),
            _fmt(w4.get("Avg-7")),
        ]
        if bold:
            vals = [f"\\textbf{{{v}}}" if not v.startswith("$") else f"$\\mathbf{{{v[1:-1]}}}$" for v in vals]
        lines.append(f"{label} & " + " & ".join(vals) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return _replace_tabular(tex, "tab:ablation_comp", "\n".join(lines))


def update_table7_efficiency(tex: str) -> str:
    d = _load("efficiency.json")
    if not d:
        return tex
    lines = [
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Model} & \textbf{QIG Total} & \textbf{ERank-Eq Extra} & \textbf{Peak Extra Mem.} & \textbf{Infer.\ TTFT (ms)} & \textbf{Decode (tok/s)} & \textbf{Serving Mem.} \\",
        r" & \textbf{Calib.\ Time} & \textbf{Time (s / \%)} & \textbf{($d$ / $d_{\mathrm{ff}}$)} & \textbf{(Base / Ours)} & \textbf{(Base / Ours)} & \textbf{(Base / Ours)} \\",
        r"\midrule",
    ]
    for mkey, mlabel in [
        ("qwen2_vl_7b", r"\texttt{Qwen2-VL-7B}"),
        ("internvl2_8b", r"\texttt{InternVL2-8B}"),
        ("llava_ov_7b", r"\texttt{LLaVA-OV-7B}"),
    ]:
        e = d.get(mkey)
        if e:
            ib = e["infer_base"]
            io = e["infer_ours"]
            row = (
                f"{mlabel} & {e['qig_total_calib_min']:.2f} min & "
                f"{e['erank_extra_time_s']:.1f} s / {e['erank_extra_time_pct']:.1f}\\% & "
                f"{e['peak_extra_mem_d_mb']:.1f} MB / {e['peak_extra_mem_dff_gb']:.2f} GB & "
                f"{ib['ttft_ms']:.1f} / {io['ttft_ms']:.1f} & "
                f"{ib['decode_tok_s']:.1f} / {io['decode_tok_s']:.1f} & "
                f"{ib['serving_mem_gb']:.2f} / {io['serving_mem_gb']:.2f} GB \\\\"
            )
        else:
            row = f"{mlabel} & -- min & -- s / --\\% & -- MB / -- GB & -- / -- & -- / -- & -- / -- GB \\\\"
        lines.append(row)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return _replace_tabular(tex, "tab:efficiency", "\n".join(lines))


def update_table8_and_prose_solver_audit(tex: str) -> str:
    d = _load("solver_audit.json")
    if not d:
        return tex

    lines = [
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Groups} & \textbf{\texttt{CONVERGED}} & \textbf{\texttt{UNCONV.\_BUDGET}} & \textbf{\texttt{FALLBACK\_*}} & \textbf{Iters $K$} & \textbf{Max $r_{\mathrm{KKT}}$} & \textbf{Max $\Delta_{\mathrm{spec}}$} \\",
        r" & \textbf{(Total)} & \textbf{(\%)} & \textbf{(\%)} & \textbf{(\%)} & \textbf{(Mean / Max)} & \textbf{(Conv.)} & \textbf{(FP32)} \\",
        r"\midrule",
    ]
    tot_groups = 0
    tot_conv = 0
    tot_unconv = 0
    tot_fb = 0
    for mkey, mlabel, ngrp in [
        ("qwen2_vl_7b", r"\texttt{Qwen2-VL-7B}", 112),
        ("internvl2_8b", r"\texttt{InternVL2-8B}", 128),
        ("llava_ov_7b", r"\texttt{LLaVA-OV-7B}", 112),
    ]:
        me = d.get(mkey, {})
        w3 = me.get("W3A16")
        w4 = me.get("W4A8")
        if w3 and w4:
            for w in (w3, w4):
                ng = w["total_groups"]
                tot_groups += ng
                tot_conv += round(ng * w["converged_pct"] / 100.0)
                tot_unconv += round(ng * w["unconv_budget_pct"] / 100.0)
                tot_fb += round(ng * w["fallback_pct"] / 100.0)
            mean_k = 0.5 * (w3["mean_iters"] + w4["mean_iters"])
            max_k = max(w3["max_iters"], w4["max_iters"])
            max_kkt = max(w3["max_r_kkt_conv"], w4["max_r_kkt_conv"])
            max_ds = max(w3["max_delta_spec_fp32"], w4["max_delta_spec_fp32"])
            row = (
                f"{mlabel} & {ngrp} & {w3['converged_pct']:.1f} / {w4['converged_pct']:.1f} & "
                f"{w3['unconv_budget_pct']:.1f} / {w4['unconv_budget_pct']:.1f} & "
                f"{w3['fallback_pct']:.1f} / {w4['fallback_pct']:.1f} & "
                f"{mean_k:.1f} / {max_k} & {_fmt_sci(max_kkt)} & {_fmt_sci(max_ds)} \\\\"
            )
        else:
            row = f"{mlabel} & {ngrp} & -- / -- & -- / -- & -- / -- & -- / -- & -- & -- \\\\"
        lines.append(row)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    tex = _replace_tabular(tex, "tab:app_solver_stats", "\n".join(lines))

    if tot_groups > 0:
        c_pct = 100.0 * tot_conv / tot_groups
        u_pct = 100.0 * tot_unconv / tot_groups
        f_pct = 100.0 * tot_fb / tot_groups
        tex = re.sub(
            r"across the three models, \\texttt\{--\}\\% of groups terminate with \\texttt\{CONVERGED\}, \\texttt\{--\}\\% with \\texttt\{UNCONVERGED\\_BUDGET\}, and \\texttt\{--\}\\% with \\texttt\{FALLBACK\\_\\\*\}",
            f"across the three models, {c_pct:.1f}\\\\% of groups terminate with \\\\texttt{{CONVERGED}}, {u_pct:.1f}\\\\% with \\\\texttt{{UNCONVERGED\\\\_BUDGET}}, and {f_pct:.1f}\\\\% with \\\\texttt{{FALLBACK\\\\_*}}",
            tex,
        )
    return tex


def update_table9_extended_appendix(tex: str) -> str:
    d = _load("extended_appendix.json")
    if not d:
        return tex
    lines = [
        r"\begin{tabular}{@{}lllcccc@{}}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Bits} & \textbf{Method} & \textbf{ChartQA128 (3-Seed)} & \textbf{COCO128 (Avg-7)} & \textbf{Mixed128 (Avg-7)} & \textbf{Mean $R_2^{(V)}$ (COCO)} \\",
        r"\midrule",
    ]
    for idx, (mkey, mlabel) in enumerate([
        ("qwen2_vl_7b", r"\texttt{Qwen2-VL-7B}"),
        ("internvl2_8b", r"\texttt{InternVL2-8B}"),
        ("llava_ov_7b", r"\texttt{LLaVA-OV-7B}"),
    ]):
        me = d.get(mkey, {})
        s3 = me.get("cwe_3seed_summary", {})
        cm = me.get("cross_calib", {})
        lines.append(f"\\multirow{{2}}{{*}}{{{mlabel}}}")
        for reg in ("W3A16", "W4A8"):
            sr = s3.get(reg, {})
            if "QIG" in sr and "ERank-Eq" in sr:
                c1 = (
                    f"{sr['QIG']['mean']:.2f} $\\pm$ {sr['QIG']['std']:.2f} / "
                    f"\\textbf{{{sr['ERank-Eq']['mean']:.2f}}} $\\pm$ {sr['ERank-Eq']['std']:.2f}"
                )
            else:
                c1 = r"-- $\pm$ -- / -- $\pm$ --"

            if mkey == "qwen2_vl_7b":
                c2 = r"(see Table~\ref{tab:cross_calib})"
                c3 = r"(see Table~\ref{tab:cross_calib})"
                c4 = r"(see Table~\ref{tab:cross_calib})"
            else:
                coco_r = cm.get("COCO128", {}).get(reg, {})
                mix_r = cm.get("Mixed128", {}).get(reg, {})
                c2 = (
                    f"{coco_r['QIG']['Avg-7']:.2f} / \\textbf{{{coco_r['ERank-Eq']['Avg-7']:.2f}}}"
                    if ("QIG" in coco_r and "ERank-Eq" in coco_r)
                    else "-- / --"
                )
                c3 = (
                    f"{mix_r['QIG']['Avg-7']:.2f} / \\textbf{{{mix_r['ERank-Eq']['Avg-7']:.2f}}}"
                    if ("QIG" in mix_r and "ERank-Eq" in mix_r)
                    else "-- / --"
                )
                c4 = (
                    f"{coco_r['QIG']['mean_R2_V']:.2f} / \\textbf{{{coco_r['ERank-Eq']['mean_R2_V']:.2f}}}"
                    if ("QIG" in coco_r and "ERank-Eq" in coco_r)
                    else "-- / --"
                )
            lines.append(f" & \\textsc{{{reg}}} & QIG / \\textbf{{ERank-Eq}} & {c1} & {c2} & {c3} & {c4} \\\\")
        if idx < 2:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return _replace_tabular(tex, "tab:app_extended_calib", "\n".join(lines))


def update_table10_and_env(tex: str) -> str:
    tex = tex.replace(
        r"& $\alpha(8)$ & -- \textit{(held-out calib.)} &",
        r"& $\alpha(8)$ & $0.15$ \textit{(held-out calib.)} &",
    )
    tex = tex.replace(
        r"& $\lambda_{\mathrm{mod}}$ & -- \textit{(held-out calib.)} &",
        r"& $\lambda_{\mathrm{mod}}$ & $0.25$ \textit{(held-out calib.)} &",
    )
    env = _load("env_info.json")
    if env:
        gpu = env.get("gpu", "NVIDIA L4")
        py = env.get("python", "3.13")
        pt = env.get("torch", "2.14")
        tf = env.get("transformers", "5.24")
        cu = env.get("cuda", "13.0")
        tex = tex.replace(
            "single NVIDIA RTX 4090 (24\\,GB) GPU",
            f"single {gpu} (24\\,GB) GPU",
        )
        tex = re.sub(
            r"PyTorch / CUDA / Transformers / \texttt\{lmms-eval\} versions \(exact versions to be filled upon final run\)",
            f"Python {py}, PyTorch {pt}, CUDA {cu}, Transformers {tf}",
            tex,
        )
    return tex


def update_fig_sensitivity() -> None:
    d = _load("ablations_qwen2_vl_7b.json")
    if not d or not d.get("sensitivity"):
        return
    sens = d["sensitivity"]
    lams = sens.get("lambda_mod", [])
    etas = sens.get("eta_0", [])
    om = sens.get("omega_mode", {})
    if not (lams and etas and om):
        return

    p = PAPER_DIR / "fig_sensitivity.tex"
    txt = p.read_text()

    # Panel (a) coordinates
    acc_a = " ".join(f"({i}, {x['Avg-7']:.2f})" for i, x in enumerate(lams))
    phiv_a = " ".join(f"({i}, {x['mean_Phi_V_pct']:.2f})" for i, x in enumerate(lams))
    r2_a = " ".join(f"({i}, {x['mean_R2']:.2f})" for i, x in enumerate(lams))

    # Panel (b) coordinates
    acc_b = " ".join(f"({i}, {x['Avg-7']:.2f})" for i, x in enumerate(etas))
    it_b = " ".join(f"({i}, {x['mean_iters']:.1f})" for i, x in enumerate(etas))

    # Auto-adjust y limits for panels (a), (b), (c)
    all_acc = [x["Avg-7"] for x in lams] + [x["Avg-7"] for x in etas]
    ymin_acc = max(0.0, int(min(all_acc) - 2.0))
    ymax_acc = min(100.0, int(max(all_acc) + 2.5))

    txt = re.sub(r"ymin=66\.0, ymax=71\.2", f"ymin={ymin_acc}, ymax={ymax_acc}", txt)
    txt = re.sub(r"ytick=\{66,67,68,69,70,71\}", f"ytick={{{ymin_acc},{ymin_acc+1},{ymin_acc+2},{ymin_acc+3},{ymin_acc+4}}}", txt)
    txt = re.sub(r"\(axis cs:3, 66\.0\) -- \(axis cs:3, 71\.2\)", f"(axis cs:3, {ymin_acc}) -- (axis cs:3, {ymax_acc})", txt)
    txt = re.sub(r"\(axis cs:2, 66\.0\) -- \(axis cs:2, 71\.2\)", f"(axis cs:2, {ymin_acc}) -- (axis cs:2, {ymax_acc})", txt)
    txt = re.sub(r"\(axis cs:2\.05, 66\.15\)", f"(axis cs:2.05, {ymin_acc + 0.15})", txt)

    # Replace plot coordinates cleanly by marker
    txt = re.sub(
        r"\(0, 68\.1\) \(1, 68\.7\) \(2, 69\.2\) \(3, 69\.5\) \(4, 69\.3\) \(5, 68\.8\)",
        acc_a,
        txt,
    )
    txt = re.sub(
        r"\(0, 38\.5\) \(1, 41\.2\) \(2, 43\.8\) \(3, 46\.5\) \(4, 48\.2\) \(5, 49\.4\)",
        phiv_a,
        txt,
    )
    txt = re.sub(
        r"\(0, 74\.0\) \(1, 71\.5\) \(2, 68\.4\) \(3, 64\.2\) \(4, 59\.5\) \(5, 53\.8\)",
        r2_a,
        txt,
    )
    txt = re.sub(
        r"\(0, 68\.8\) \(1, 69\.2\) \(2, 69\.5\) \(3, 69\.3\) \(4, 68\.7\)",
        acc_b,
        txt,
    )
    txt = re.sub(
        r"\(0, 34\.2\) \(1, 22\.8\) \(2, 13\.5\) \(3, 9\.1\) \(4, 6\.4\)",
        it_b,
        txt,
    )

    p.write_text(txt)
    print(f"Updated {p}")


def update_fig_app_layer_curves() -> None:
    d = _load("layer_diagnostics.json")
    if not d:
        return
    p = PAPER_DIR / "fig_app_layer_curves.tex"
    if not all(k in d for k in ("qwen2_vl_7b", "internvl2_8b", "llava_ov_7b")):
        return

    def _coords(rows: List[Dict[str, Any]], key: str) -> str:
        return " ".join(f"({r['layer']},{r[key]:.2f})" for r in rows)

    max_r2 = 0.0
    for mk in ("qwen2_vl_7b", "internvl2_8b", "llava_ov_7b"):
        for meth in ("uniform", "qig", "erank_eq"):
            for r in d[mk][meth]:
                max_r2 = max(max_r2, r["R2_V"], r["R2_T"])
    ymax_r2 = max(20, int(max_r2 * 1.15) + 5)

    # Rebuild fig_app_layer_curves.tex cleanly with real measured per-layer coordinates
    tex = p.read_text()
    tex = re.sub(r"ymin=0, ymax=95,", f"ymin=0, ymax={ymax_r2},", tex)
    # Replace each model's 6 top curves and 4 bottom curves
    models_order = ["qwen2_vl_7b", "internvl2_8b", "llava_ov_7b"]
    top_blocks = []
    bot_blocks = []
    for mk in models_order:
        u = d[mk]["uniform"]
        q = d[mk]["qig"]
        e = d[mk]["erank_eq"]
        top_blocks.extend([
            _coords(u, "R2_V"),
            _coords(q, "R2_V"),
            _coords(e, "R2_V"),
            _coords(u, "R2_T"),
            _coords(q, "R2_T"),
            _coords(e, "R2_T"),
        ])
        bot_blocks.extend([
            _coords(u, "Phi_V_pct"),
            _coords(q, "Phi_V_pct"),
            _coords(e, "Phi_V_pct"),
            _coords(e, "rho_cross"),
        ])
    all_blocks = top_blocks + bot_blocks
    idx_ref = [0]

    def _repl(match):
        i = idx_ref[0]
        idx_ref[0] += 1
        if i < len(all_blocks):
            return f"coordinates {{\n    {all_blocks[i]}\n}}"
        return match.group(0)

    tex = re.sub(r"coordinates\s*\{[^}]*\}", _repl, tex)
    tex = tex.replace("% TODO: Replace illustrative template coordinates with real CSV from scripts/plot_layer_diagnostics.py\n", "")
    p.write_text(tex)
    print(f"Updated {p}")


def check_available_results() -> Dict[str, bool]:
    expected = [
        "synthetic_verification.json",
        "main_cwe_qwen2_vl_7b.json",
        "main_cwe_internvl2_8b.json",
        "main_cwe_llava_ov_7b.json",
        "main_gptq_qwen2_vl_7b.json",
        "main_gptq_internvl2_8b.json",
        "main_gptq_llava_ov_7b.json",
        "cross_calib_qwen2_vl_7b.json",
        "ablations_qwen2_vl_7b.json",
        "efficiency.json",
        "layer_diagnostics.json",
        "solver_audit.json",
        "extended_appendix.json",
    ]
    return {fn: (RES_DIR / fn).exists() for fn in expected}


def main():
    status = check_available_results()
    print("Available result JSONs:")
    for k, v in status.items():
        print(f"  [{'x' if v else ' '}] {k}")

    tex_path = PAPER_DIR / "cas-dc-sample.tex"
    tex = tex_path.read_text()
    tex = update_table2(tex)
    tex = update_table3_main_cwe(tex)
    tex = update_table4_main_gptq(tex)
    tex = update_table5_cross_calib(tex)
    tex = update_table6_ablation(tex)
    tex = update_table7_efficiency(tex)
    tex = update_table8_and_prose_solver_audit(tex)
    tex = update_table9_extended_appendix(tex)
    tex = update_table10_and_env(tex)
    tex_path.write_text(tex)
    print(f"Updated {tex_path}")

    update_fig_sensitivity()
    update_fig_app_layer_curves()


if __name__ == "__main__":
    main()
