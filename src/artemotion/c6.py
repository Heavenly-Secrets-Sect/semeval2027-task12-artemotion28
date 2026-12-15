"""C6 (round c6-r1; final fit ff-r2): the confirmatory test of A6 vs b3 (PROTOCOL 2026-12-16, cycles.md C6).

A6 (per family text / mm) = nested log-linear blend {floor, e5, af_plain_tapt_l96} with the C4 procedure (simplex step
.1, nested weights on the other folds' OOF rows, tau .5, fit-set prior). H6: A6 replaces b3 only if BOTH families pass
the C4 rules (1)-(5) on 5 seeds with b3 as the comparison blend (rule 5 = c4.paired_compare A6 vs b3) and the dev check
(train-only fits, 5 seeds): dev gain over the dev floor > 0 and mean dev F1(A6) > mean dev F1(b3). Exploratory only:
{floor, e5, af, tiny-aya} (seed 42) and x3 (floor + e5 + XLM-R-large, 3 seeds), no p-values.

    python -m artemotion.c6 merge --roots R1,R2,.. --c4-roots C1,..,C10 --out outputs/c6 [--write-ff-config]

--roots: unzipped c5-r1 s6..s10 (af CV seeds 42/123/2024, dev s42), c6-r1 s31, s32 (af seeds 7/99, dev 123/2024/7/99)
and, for the exploratory rows, c5-r2 s14, s16, s18 (tiny-aya) and c4-r1 s5..s10 (XLM-R-large) via --c4-roots.
--c4-roots: unzipped c4-r1 s1..s10 (floor, e5, XLM-R-base fine-tune: CV and dev, 5 seeds). c4 roots are searched
first, so the floors are the c4-r1 files (the c5/c6 in-session floors are only checked for bit equality).
--write-ff-config: copy the A6 all-train-OOF weights (w_all_rows per seed and family) and the verdict into
configs/FF_A6.json (read by ff6; its sessions refuse to run unless the verdict is 'A6 replaces b3').
Exit: 0 verdict computed, 2 incomplete (seeds / folds / dev predictions missing: b3 stays), 3 in-session floors differ.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from . import c4, c5

AF = c5.C6_ARM
TINYAYA = "llm_tinyaya_plain_l256"
c4.EXTRA_COMPS.update({"af": AF, "tinyaya": TINYAYA})
FAMS = ("text", "mm")
SEEDS5 = c4.SEEDS5
A6 = ("floor", "e5", "af")
B3 = ("floor", "e5", "ft")
CONF = {"a6": A6, c4.PRIMARY: B3, c4.SECOND: ("floor", "e5")}
EXPL = {"text": {"x_a6_tinyaya": A6 + ("tinyaya",), "x3_floor_e5_large": ("floor", "e5", "large")},
        "mm": {"x_a6_tinyaya": A6 + ("tinyaya",)}}
PASS = "A6 replaces b3"
STAYS = "b3 stays"
INCOMPLETE = "incomplete (b3 stays)"
FLOORS_DIFFER = "in-session floors differ from c4-r1 (b3 stays)"
FF_CFG = Path(__file__).resolve().parents[2] / "configs" / "FF_A6.json"


def h6_family(fam, rep_fam, pair):
    """C4 rules (1)-(5) for A6 with b3 as the comparison blend, plus the dev check vs b3. Pure (unit-tested)."""
    a, b = rep_fam["blends"].get("a6", {}), rep_fam["blends"].get(c4.PRIMARY, {})
    miss = []
    for name, e in (("a6", a), ("b3", b)):
        if len(e.get("seeds", [])) < 5:
            miss.append(f"{name}: CV seeds {e.get('seeds', [])}")
        if e.get("dev_seeds", 0) < 5:
            miss.append(f"{name}: dev seeds {e.get('dev_seeds', 0)}")
        if e.get("incomplete"):
            miss.append(f"{name}: partial folds {e['incomplete']}")
    if miss or "vs_floor" not in a or pair.get("pass") is None:
        return {"family": fam, "verdict": INCOMPLETE, "missing": miss or ["paired comparison not computed"]}
    if fam == "mm":
        gate = bool(a.get("cv_decoy_pass_all_seeds") and a.get("dev_decoy_pass_all_seeds"))
    else:
        gate = bool((a.get("cv_text_agreement_min") or 0) >= 0.99 and (a.get("dev_text_agreement_min") or 0) >= 0.99)
    dev_vs_b3 = a["dev_f1"]["mean"] - b["dev_f1"]["mean"]
    rules = {"r1_beats_floor": bool(a["vs_floor"]["beats_floor"]),
             "r2_every_seed_ci_vs_floor_gt_0": bool(a.get("bootstrap_all_seeds_ci_excludes_0")),
             "r3a_dev_gain_vs_floor_gt_0": bool((a.get("dev_gain_vs_floor") or -1) > 0),
             "r3b_dev_gain_vs_b3_gt_0": bool(dev_vs_b3 > 0),
             "r4_decoy_gate" if fam == "mm" else "r4_text_agreement": gate,
             "r5_paired_vs_b3": bool(pair["pass"])}
    return {"family": fam, "verdict": PASS if all(rules.values()) else STAYS, "rules": rules,
            "cv_a6": a["nested_f1"], "cv_b3": b["nested_f1"], "cv_floor": a["floor_f1"],
            "paired_mean_diff": pair.get("mean"), "paired_sd": pair.get("sd_of_diffs"),
            "dev_a6": a["dev_f1"], "dev_b3": b["dev_f1"], "dev_floor": a.get("dev_floor_f1"), "dev_gain_vs_b3": dev_vs_b3}


def h6_joint(fams):
    """Joint verdict: A6 replaces b3 only if every family passes; any incomplete family -> incomplete."""
    vs = [f["verdict"] for f in fams.values()]
    if any(v == INCOMPLETE for v in vs):
        return INCOMPLETE
    return PASS if all(v == PASS for v in vs) else STAYS


def ff_weights(rep):
    """{fam: {seed: w_all_rows}} of A6 (the weights the final fit uses; chosen on all train OOF rows, never dev)."""
    out = {}
    for fam in FAMS:
        ps = rep[fam]["blends"]["a6"]["per_seed"]
        out[fam] = {str(s): ps[str(s)]["w_all_rows"] for s in SEEDS5 if "w_all_rows" in ps.get(str(s), {})}
    return out


def write_ff_config(rep, path=FF_CFG):
    c = json.loads(Path(path).read_text())
    w = ff_weights(rep)
    complete = all(len(w[f]) == len(SEEDS5) for f in FAMS)
    floors_bad = bool((rep.get("floor_equality") or {}).get("bad"))   # merge exit 3: never unlock ff-r2
    c["st1"]["weights"]["a6"] = w if complete and not floors_bad else None
    c["h6_verdict"] = FLOORS_DIFFER if floors_bad else (rep["H6"]["verdict"] if complete else INCOMPLETE)
    c["h6_source"] = {"report": "outputs/c6/report_c6_merged.json", "written": time.strftime("%F %T"),
                      "per_family": {f: rep["H6"]["families"][f]["verdict"] for f in FAMS}}
    Path(path).write_text(json.dumps(c, indent=2) + "\n")
    return c


def cmd_merge(a):
    from . import experiments as ex
    roots = [r for r in a.roots.split(",") if r]
    c4_roots = [r for r in a.c4_roots.split(",") if r]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    w = ex.World()
    c4._LANGS[:] = sorted(w.rows1["language"].unique())
    tr, _ = w.train_val(w.rows1)
    inp = ex.dev_st1_inputs(w, "dev")
    search = c4_roots + roots   # c4 first: floor / e5 / ft are the c4-r1 files
    n_boot = int(a.n_boot)
    rep = {"roots": roots, "c4_roots": c4_roots, "n_boot": n_boot}
    rep["floor_equality"] = {k: v for k, v in c5.Merger(roots, c4_roots, out).floor_equality().items() if k != "files"}
    fams = {}
    for fam in FAMS:
        preds = {}
        r = c4.eval_family(search, fam, tr, inp, n_boot, blends=CONF, preds_out=preds)
        r["a6_vs_b3"] = c4.paired_compare(r["blends"], preds, n_boot, a="a6", b=c4.PRIMARY)
        r["H6"] = h6_family(fam, r, r["a6_vs_b3"])
        x = c4.eval_family(search, fam, tr, inp, 0, blends=EXPL[fam])   # exploratory: no bootstrap, no p-values
        r["exploratory"] = {k: v for k, v in x["blends"].items()}
        rep[fam] = r
        fams[fam] = r["H6"]
    rep["H6"] = {"verdict": h6_joint(fams), "families": fams}
    (out / "report_c6_merged.json").write_text(json.dumps(rep, indent=1, default=c4._jsonable))
    for fam in FAMS:
        print(f"H6 {fam}:", json.dumps(fams[fam], default=c4._jsonable)[:900], flush=True)
        for k, v in rep[fam]["exploratory"].items():
            print(f"  exploratory {fam} {k}: seeds {v.get('seeds')} nested {v.get('nested_f1')}", flush=True)
    print("H6 joint verdict:", rep["H6"]["verdict"], flush=True)
    print("floor equality:", rep["floor_equality"], flush=True)
    if a.write_ff_config:
        c = write_ff_config(rep)
        print(f"wrote {FF_CFG.name}: h6_verdict {c['h6_verdict']}, a6 weights {'set' if c['st1']['weights']['a6'] else 'None'}")
    if rep["H6"]["verdict"] == INCOMPLETE:
        return 2
    if rep["floor_equality"]["bad"]:
        print(f"FAIL merge: in-session floors differ from the c4-r1 floors: {rep['floor_equality']['bad'][:5]}")
        return 3
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(required=True)
    c = sp.add_parser("merge")
    c.add_argument("--roots", default="")
    c.add_argument("--c4-roots", dest="c4_roots", default="")
    c.add_argument("--out", default="outputs/c6")
    c.add_argument("--n-boot", dest="n_boot", default="2000")
    c.add_argument("--write-ff-config", dest="write_ff_config", action="store_true")
    c.set_defaults(fn=cmd_merge)
    a = p.parse_args(argv)
    sys.exit(a.fn(a) or 0)


if __name__ == "__main__":
    main()
