"""The numbers of the article's tables and text from the score files of the final run, as Markdown. Standard library
only: it reads CSV/JSON files and does no scoring.

  timesfm-picker tables SCORES > article_tables.md

SCORES is a directory with the score files of a run (`scores/`; those of the article: `results/scores/`):
picks_summary.csv, benchmark.csv, bootstrap.csv, threshold_transfer.csv, speed.json, strata.csv, paired.csv and, for
the overlap check of Text S2, subsets_bootstrap.csv and subsets_counts.csv. Each block is headed by the table or
section of the article it belongs to. The rows of the fine-tuned SeisLM (Tables 1 and S2 to S4) come from its own
score files and are not printed here. Intervals are printed with three decimals.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

COMBOS = [("stead", "stead"), ("instance", "instance"), ("instance", "stead"), ("stead", "instance")]
NAME = {"stead": "STEAD", "instance": "INSTANCE"}
DOM = {"in": [c for c in COMBOS if c[0] == c[1]], "cross": [c for c in COMBOS if c[0] != c[1]]}  # within / across


def tables(scores: str | Path) -> str:
    """Markdown of every block, from the score files in the directory `scores`."""
    scores_dir = Path(scores)

    def rows(f):
        with open(scores_dir / f) as fh:
            return list(csv.DictReader(fh))

    summ = {
        (r["model"], r["trained_on"], r["evaluated_on"], r["phase"], r["tol"]): r
        for r in rows("picks_summary.csv")
        if r["rule"] == "dev_best" and r["split"] == "test"
    }
    bench = {(r["model"], r["trained_on"], r["evaluated_on"]): r for r in rows("benchmark.csv")}
    boot = {
        (r["trained_on"], r["evaluated_on"], r["phase"]): r
        for r in rows("bootstrap.csv")
        if r["model_a"] == "TimesFMPicker" and r["model_b"] == "PhaseNet"
    }
    tt = {
        (r["model"], r["trained_on"], r["evaluated_on"], r["phase"], r["tol"]): r
        for r in rows("threshold_transfer.csv")
        if r["rule"] == "source_dev"
    }

    def g(m, c, ph, tol="0.5s", k="f1"):
        return float(summ[(m, c[0], c[1], ph, tol)][k])

    def mean(m, dom, ph, tol="0.5s", k="f1", src=None):
        src = src or (lambda m, c: g(m, c, ph, tol, k))
        return sum(src(m, c) for c in DOM[dom]) / len(DOM[dom])

    def arrow(c):
        return f"{NAME[c[0]]} → {NAME[c[1]]}"

    def table(head, body):
        out = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
        out += ["| " + " | ".join(str(x) for x in r) + " |" for r in body]
        return "\n".join(out)

    def domtable(models, tol="0.5s"):
        return table(
            ["Model", "Within P", "Within S", "Across P", "Across S"],
            [[lab] + [f"{mean(m, d, ph, tol):.3f}" for d in ("in", "cross") for ph in "PS"] for lab, m in models],
        )

    main_rows = [
        ("TimesFM-Picker", "TimesFMPicker"),
        ("PhaseNet, retrained", "PhaseNet"),
        ("Same head on the raw waveform", "RawWaveformHead"),
        ("Same head on random TimesFM weights", "RandomTimesFMHead"),
    ]
    out = ["## Table 1", domtable(main_rows)]

    # Tables 2 and S4
    def bm(m, c, k):
        return float(bench[(m, c[0], c[1])][k])

    bench_rows = ["det_auc", "phase_mcc", "P_mae_s", "S_mae_s"]
    out += [
        "## Table 2",
        table(
            ["Model", "Datasets", "Detection AUC", "P/S MCC", "P MAE (s)", "S MAE (s)"],
            [
                [lab, {"in": "within", "cross": "across"}[d]]
                + [f"{sum(bm(m, c, k) for c in DOM[d]) / 2:.3f}" for k in bench_rows]
                for d in ("in", "cross")
                for lab, m in main_rows
                if (m, "stead", "stead") in bench
            ],
        ),
    ]
    all_rows = [
        ("TimesFM-Picker", "TimesFMPicker"),
        ("PhaseNet, retrained", "PhaseNet"),
        ("PhaseNet, pretrained", "PhaseNetPretrained"),
        ("EQTransformer, pretrained", "EQTransformerPretrained"),
        ("Same head on the raw waveform", "RawWaveformHead"),
    ]
    out += [
        "## Table S4",
        table(
            ["Combination", "Model", "Detection AUC", "P/S MCC", "P MAE (s)", "S MAE (s)"],
            [
                [arrow(c) if i == 0 else "", lab] + [f"{bm(m, c, k):.3f}" for k in bench_rows]
                for c in COMBOS
                for i, (lab, m) in enumerate(all_rows)
            ],
        ),
    ]

    # Section 3.6
    sp = json.loads((scores_dir / "speed.json").read_text())
    out += [
        "## Section 3.6 (model size and speed)",
        json.dumps(sp["params"]),
        "\n".join(
            f"{t['model']} {t['window_s']} s batch {t['batch']}: {t['x_real_time']:.0f} x real time, "
            f"latency {t['latency_1_window_s']:.2f} s"
            for t in sp["timing"]
        ),
    ]

    # Tables S2 and S3; pretrained models
    def pickrows(models, delta):
        body = []
        for c in COMBOS:
            for ph in "PS":
                for i, (lab, m) in enumerate(models):
                    r = summ[(m, c[0], c[1], ph, "0.5s")]
                    row = [
                        f"{arrow(c)}, {ph}" if i == 0 else "",
                        lab,
                        f"{float(r['thr']):.2f}",
                        f"{float(r['precision']):.3f}",
                        f"{float(r['recall']):.3f}",
                        f"{float(r['f1']):.3f}",
                        f"{1000 * float(r['res_mae_s']):.0f}",
                        f"{100 * float(r['fp_noise_rate']):.1f}",
                    ]
                    if delta:
                        b = boot[(c[0], c[1], ph)]
                        row.append(
                            f"{float(b['diff']):+.3f} \\[{float(b['ci_low']):+.3f}, {float(b['ci_high']):+.3f}\\]"
                            if i == 0
                            else ""
                        )
                    body.append(row)
        return body

    header = ["Combination, phase", "Model", "Thr.", "Precision", "Recall", "F1", "Error (ms)", "FA (%)"]
    out += [
        "## Tables S2 and S3 (P and S rows)",
        table(
            header + ["ΔF1 \\[95% CI\\]"],
            pickrows([("TimesFM-Picker", "TimesFMPicker"), ("PhaseNet", "PhaseNet")], True),
        ),
    ]
    out += [
        "## Section 3.3 and Figures 3 and 4: pretrained PhaseNet and EQTransformer",
        table(
            header, pickrows([("PhaseNet", "PhaseNetPretrained"), ("EQTransformer", "EQTransformerPretrained")], False)
        ),
    ]

    # Text S2: thresholds from the training dataset
    def ttv(m, c, ph, k):
        return float(tt[(m, c[0], c[1], ph, "0.5s")][k])

    transfer_rows = []
    for lab, m in [
        ("TimesFM-Picker", "TimesFMPicker"),
        ("PhaseNet, retrained", "PhaseNet"),
        ("PhaseNet, pretrained", "PhaseNetPretrained"),
        ("EQTransformer, pretrained", "EQTransformerPretrained"),
    ]:
        row = [lab]
        for k, f in (("f1", "{:.3f}"), ("fp_noise_rate", "{:.1f}")):
            sc = 100 if k == "fp_noise_rate" else 1
            for ph in "PS":
                a = sc * mean(m, "cross", ph, src=lambda m, c: ttv(m, c, ph, k))
                b = sc * mean(m, "cross", ph, k=k)
                row.append(f"{f.format(a)} ({f.format(b)})")
        transfer_rows.append(row)
    out += [
        "## Text S2, thresholds from the training dataset (source-dev threshold (target-dev threshold))",
        table(["Model", "P F1", "S F1", "P FA (%)", "S FA (%)"], transfer_rows),
    ]

    # Figure 2 (0.5 s)
    size_suffixes = ["_n5000", "_n10000", "_n25000", ""]

    def sizes(tol):
        body = []
        for lab, cs in [
            ("STEAD", [("stead", "stead")]),
            ("INSTANCE", [("instance", "instance")]),
            ("Across datasets", DOM["cross"]),
        ] + [(arrow(c), [c]) for c in DOM["cross"]]:
            for ph in "PS":
                for i, (ml, m) in enumerate([("TimesFM-Picker", "TimesFMPicker"), ("PhaseNet", "PhaseNet")]):
                    body.append(
                        [f"{lab}, {ph}" if i == 0 else "", ml]
                        + [f"{sum(g(m + s, c, ph, tol) for c in cs) / len(cs):.3f}" for s in size_suffixes]
                    )
        return table(["Test, phase", "Model", "5k", "10k", "25k", "50k"], body)

    out += ["## Figure 2 (F1 against the number of training traces), 0.5 s", sizes("0.5s")]
    out += ["## Figure 2 at 0.1 s (Section 3.2)", sizes("0.1s")]

    # Table 1 at 0.1 s
    per_combo = [
        [arrow(c) if i == 0 else "", lab] + [f"{g(m, c, ph, '0.1s'):.3f}" for ph in "PS"]
        for c in COMBOS
        for i, (lab, m) in enumerate(main_rows[:2])
    ]
    out += [
        "## Table 1 at 0.1 s, and F1 (0.1 s) per combination",
        domtable(main_rows, "0.1s"),
        table(["Combination", "Model", "P", "S"], per_combo),
    ]

    # Text S2: seeds
    seed_rows = [
        [lab if k == 0 else "", k + 1] + [f"{mean(m + s, d, ph):.3f}" for d in ("in", "cross") for ph in "PS"]
        for lab, m in main_rows[:2]
        for k, s in enumerate(["", "_s1", "_s2"])
    ]
    out += [
        "## Text S2, random seeds",
        table(["Model", "Run", "Within P", "Within S", "Across P", "Across S"], seed_rows),
    ]

    # Sections 3.4 and 3.5
    st = rows("strata.csv")

    def strat(ev, tr, ph, var, b, m):
        return next(
            r
            for r in st
            if (r["evaluated_on"], r["trained_on"], r["phase"], r["variable"], r["bin"], r["model"])
            == (ev, tr, ph, var, b, m)
        )

    lines = []
    for lab, m in [("TimesFM-Picker", "TimesFMPicker"), ("PhaseNet", "PhaseNet")]:
        lines.append(
            f"{lab} {arrow(('stead', 'stead'))} P err {1000 * g(m, ('stead', 'stead'), 'P', k='res_mae_s'):.0f} ms; "
            f"{arrow(('instance', 'stead'))} P err {1000 * g(m, ('instance', 'stead'), 'P', k='res_mae_s'):.0f}, "
            f"S err {1000 * g(m, ('instance', 'stead'), 'S', k='res_mae_s'):.0f}; "
            f"{arrow(('stead', 'instance'))} P err {1000 * g(m, ('stead', 'instance'), 'P', k='res_mae_s'):.0f} "
            f"bias {1000 * g(m, ('stead', 'instance'), 'P', k='res_mean_s'):+.0f} ms"
        )
        for ev, tr in (("stead", "instance"), ("instance", "stead")):
            for ph in "PS":
                r = strat(ev, tr, ph, "snr_db", "[0.0, 10.0)", m)
                lines.append(f"  {lab} {arrow((tr, ev))} {ph} SNR 0-10: recall {float(r['recall']):.3f} n {r['n']}")
        for r in st:
            if r["model"] == m and r["variable"] in ("distance_km", "channel") and r["trained_on"] != r["evaluated_on"]:
                mae = f"{float(r['mae_ms']):.0f} ms" if r["mae_ms"] else "-"  # empty when no arrival was found
                lines.append(
                    f"  {lab} {arrow((r['trained_on'], r['evaluated_on']))} {r['phase']} {r['variable']} {r['bin']}: "
                    f"recall {float(r['recall']):.3f} mae {mae} n {r['n']}"
                )
    for r in rows("paired.csv"):
        lines.append(
            f"both-picked {arrow((r['trained_on'], r['evaluated_on']))} {r['phase']} n {r['n']}: "
            f"{float(r['mae_ms_a']):.0f} / {float(r['mae_ms_b']):.0f} ms"
        )
    out += ["## Sections 3.4 and 3.5 (recall by SNR, timing on the arrivals found by both pickers)", "\n".join(lines)]

    # Text S2: development-selected PhaseNet (label width 0.2 s, batch 256)
    tuned = "PhaseNet_g20b256"
    bsel = {
        (r["trained_on"], r["evaluated_on"], r["phase"]): r
        for r in rows("bootstrap.csv")
        if r["model_a"] == "TimesFMPicker" and r["model_b"] == tuned
    }
    tuned_rows = []
    for c in COMBOS:
        for ph in "PS":
            b = bsel[(c[0], c[1], ph)]
            tuned_rows.append(
                [f"{arrow(c)}, {ph}"]
                + [f"{g(m, c, ph):.3f}" for m in ("TimesFMPicker", "PhaseNet", tuned)]
                + [f"{float(b['diff']):+.3f} \\[{float(b['ci_low']):+.3f}, {float(b['ci_high']):+.3f}\\]"]
            )
    out += [
        "## Text S2, PhaseNet tuned on the development splits",
        table(
            [
                "Combination, phase",
                "TimesFM-Picker",
                "PhaseNet, benchmark recipe",
                "PhaseNet, selected",
                "ΔF1 \\[95% CI\\]",
            ],
            tuned_rows,
        ),
    ]

    # Text S2: F1 differences on test subsets without station or event overlap (intervals over records and over
    # stations for the subsets across datasets)
    if (scores_dir / "subsets_bootstrap.csv").exists():
        sb = {(r["subset"], r["tol"], r["phase"], r["resample"]): r for r in rows("subsets_bootstrap.csv")}
        cnt = {r["subset"]: r for r in rows("subsets_counts.csv")}
        subset_rows = [
            ("STEAD->INSTANCE, stations not in STEAD", True),
            ("STEAD->INSTANCE, stations also in STEAD", True),
            ("STEAD->STEAD, events not in the training split", False),
            ("INSTANCE->STEAD, stations not in INSTANCE", True),
        ]
        overlap_rows = []
        for sub, ci in subset_rows:
            row = [sub.replace("->", " → "), f"{int(cnt[sub]['test_event_records']):,}"]
            for tol in ("0.5s", "0.1s"):
                for ph in "PS":
                    r = sb[(sub, tol, ph, "record")]
                    cell = f"{float(r['diff']):+.3f}"
                    if ci and tol == "0.5s":
                        s_ = sb[(sub, tol, ph, "station")]
                        cell += (
                            f" \\[{float(r['ci_low']):+.3f}, {float(r['ci_high']):+.3f}\\]"
                            f" \\[{float(s_['ci_low']):+.3f}, {float(s_['ci_high']):+.3f}\\]"
                        )
                    row.append(cell)
            overlap_rows.append(row)
        out += [
            "## Text S2, dataset overlap",
            table(["Subset", "Event records", "P, 0.5 s", "S, 0.5 s", "P, 0.1 s", "S, 0.1 s"], overlap_rows),
        ]
    return "\n\n".join(out)
