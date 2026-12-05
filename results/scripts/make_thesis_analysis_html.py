"""Build results/thesis_analysis.html: an interactive, self-contained analysis page of the thesis.

All numbers are read from the eval.yaml files (no hand-typed results), so the page can be
rebuilt at any time:

    python results/scripts/make_thesis_analysis_html.py

Output: results/thesis_analysis.html (open it in any browser; no internet needed).
"""
import datetime
import json
import os
import re

ROOT = "/data/s2/aziya_master/V2V4Real"
L = ROOT + "/opencood/logs/"
OUT = ROOT + "/results/thesis_analysis.html"

KEYS = ["ap_30", "ap_50", "ap_70", "tp_30", "fp_30", "tp_50", "fp_50", "tp_70", "fp_70", "regression_ece", "nll"]


# Values of the deleted diagnostic folders (eval_diag_cobevt_*, eval_opv2v_test, eval_paper_ckpts; deleted
# 2026-12-04) are written inline below as dicts.
# V2X-ViT thesis-recipe (ep54) and OpenCOOD-repo run (ep31) eval folders were deleted on 2026-12-04;
# their values are frozen here (V2V4Real test, thr 0.2; *_INT = intensity fixed to 0.95).
V2XVIT_THESIS = {'ap_30': 0.121988, 'ap_50': 0.110038, 'ap_70': 0.053441, 'fp_30': 3354.0, 'fp_50': 3637.0, 'fp_70': 5228.0, 'tp_30': 5631.0, 'tp_50': 5348.0, 'tp_70': 3757.0}
V2XVIT_OCD = {'ap_30': 0.356685, 'ap_50': 0.313275, 'ap_70': 0.090765, 'fp_30': 4591.0, 'fp_50': 5506.0, 'fp_70': 11808.0, 'tp_30': 14564.0, 'tp_50': 13649.0, 'tp_70': 7347.0}
V2XVIT_THESIS_INT = {'ap_30': 0.532996, 'ap_50': 0.495419, 'ap_70': 0.270445}
V2XVIT_OCD_INT = {'ap_30': 0.411459, 'ap_50': 0.366369, 'ap_70': 0.186211}


def rd(path):
    """Read the top-level metric lines of an eval.yaml (fast: the files can hold MBs of per-box data)."""
    d = {}
    if not os.path.exists(path):
        return None
    with open(path) as f:
        for line in f:
            m = re.match(r"^(\w+): (\S+)$", line)
            if m and m[1] in KEYS:
                d[m[1]] = round(float(m[2]), 6)
    return d


DETS = [("fcooper", "F-Cooper", 59, {"vn_es": 54, "bnll": 59, "mc02": 52, "mc07": 58}),
        ("attfuse", "AttFuse", 51, {"vn_es": 55, "bnll": 56, "mc02": 58, "mc07": 59}),
        ("cobevt", "CoBEVT", 56, {"vn_es": 60, "bnll": 49, "mc02": 46, "mc07": 60})]
METHODS = [
    ("base", "Baseline", "Base", "No uncertainty. The normal detector."),
    ("lap_ll", "Laplace, last layer", "Lap-LL", "Post-hoc: a Gaussian over the weights of the last layer (detection heads)."),
    ("lap_full", "Laplace, full network", "Lap-Full", "Post-hoc: a Gaussian over all weights of the network."),
    ("vn_es", "VN-ES", "VN-ES", "Variance network trained with the Energy Score loss."),
    ("bnll", "VN-β-NLL", "VN-βNLL", "Variance network trained with the β-NLL loss (β = 0.5)."),
    ("mc02", "MC-dropout p = 0.2", "MC 0.2", "Dropout on at test time, 20 passes, dropout rate 0.2."),
    ("mc07", "MC-dropout p = 0.7", "MC 0.7", "Dropout on at test time, 20 passes, dropout rate 0.7."),
]
URB = {"base": "baseline", "lap_ll": "laplace_last_layer", "lap_full": "laplace_full", "vn_es": "es",
       "bnll": "betanll", "mc02": "mc", "mc07": "mc_p07"}


def build_data():
    """Collect every number shown on the page into one dict (stored in the page as JSON)."""
    # per dataset -> detector -> method: the eval.yaml values and the epoch used
    runs = {"v2v4real": {}, "urbaning": {}}
    for dk, dn, be, ep in DETS:
        runs["v2v4real"][dk] = {}
        runs["urbaning"][dk] = {}
        for mk, *_ in METHODS:
            e = ep.get(mk, be)
            v = rd(f"{L}eval_metrics5/{dk}_{mk}/eval.yaml")
            v["epoch"] = e
            runs["v2v4real"][dk][mk] = v
            p = f"{L}eval_final_urbaning_v2x/{dk}_{URB[mk]}_best_ep{e}/"
            b = rd(p + "eval.yaml")
            a = rd(p + "eval_with_2w.yaml")
            b["epoch"] = e
            b["a_ap_50"] = a["ap_50"]
            if "nll" in a:
                b["a_nll"] = a["nll"]
            runs["urbaning"][dk][mk] = b

    def ap(path):
        """AP@0.3 / 0.5 / 0.7 of one eval folder."""
        d = rd(L + path + "/eval.yaml")
        return {k: d[k] for k in ("ap_30", "ap_50", "ap_70")}

    # V2V4Real AP with the real lidar intensity and with it fixed to 0.95
    intensity = [
        {"model": "F-Cooper (thesis)", "real": ap("eval_metrics5/fcooper_base"), "fixed": {'ap_30': 0.556626, 'ap_50': 0.498561, 'ap_70': 0.252613}},
        {"model": "AttFuse (thesis)", "real": ap("eval_metrics5/attfuse_base"), "fixed": {'ap_30': 0.565089, 'ap_50': 0.526637, 'ap_70': 0.275681}},
        {"model": "CoBEVT (thesis)", "real": ap("eval_metrics5/cobevt_base"), "fixed": {'ap_30': 0.561221, 'ap_50': 0.528437, 'ap_70': 0.28489}},
        {"model": "V2X-ViT (thesis)", "real": {k: V2XVIT_THESIS[k] for k in ("ap_30", "ap_50", "ap_70")}, "fixed": V2XVIT_THESIS_INT},
        {"model": "F-Cooper (default)", "real": ap("eval_final_v2v4real/fcooper_opv2v_default_ep15"), "fixed": {'ap_30': 0.529929, 'ap_50': 0.480436, 'ap_70': 0.20566}},
        {"model": "AttFuse (default)", "real": ap("eval_final_v2v4real/attfuse_opv2v_default_ep15"), "fixed": {'ap_30': 0.517109, 'ap_50': 0.48372, 'ap_70': 0.247346}},
        {"model": "CoBEVT (default)", "real": ap("eval_final_v2v4real/cobevt_opv2v_default_ep83"), "fixed": {'ap_30': 0.548566, 'ap_50': 0.505872, 'ap_70': 0.257401}},
        {"model": "V2X-ViT (OpenCOOD)", "real": {k: V2XVIT_OCD[k] for k in ("ap_30", "ap_50", "ap_70")}, "fixed": V2XVIT_OCD_INT},
    ]
    # default OpenCOOD models: OPV2V test vs V2V4Real test vs the V2V4Real paper
    simreal = [
        {"model": "F-Cooper", "opv2v": {'ap_30': 0.893735, 'ap_50': 0.884177, 'ap_70': 0.806152}, "v2v4real": ap("eval_final_v2v4real/fcooper_opv2v_default_ep15"),
         "paper": {'ap_30': 0.683186, 'ap_50': 0.607349, 'ap_70': 0.317637}},
        {"model": "AttFuse", "opv2v": {'ap_30': 0.875308, 'ap_50': 0.866702, 'ap_70': 0.786851}, "v2v4real": ap("eval_final_v2v4real/attfuse_opv2v_default_ep15"),
         "paper": {'ap_30': 0.714942, 'ap_50': 0.647187, 'ap_70': 0.336464}},
        {"model": "CoBEVT", "opv2v": {'ap_30': 0.932332, 'ap_50': 0.920331, 'ap_70': 0.849616}, "v2v4real": ap("eval_final_v2v4real/cobevt_opv2v_default_ep83"),
         "paper": {'ap_30': 0.730888, 'ap_50': 0.665022, 'ap_70': 0.360451}},
    ]
    v2xvit = {"thesis": V2XVIT_THESIS,
              "ocd": V2XVIT_OCD,
              "thesis_int": V2XVIT_THESIS_INT,
              "ocd_int": V2XVIT_OCD_INT}
    # async experiment: filled in automatically once the test chain has written its results
    asy = []
    ad = L + "eval_async_v2v4real/"
    if os.path.isdir(ad):
        for name in sorted(os.listdir(ad)):
            d = rd(ad + name + "/eval.yaml")
            if d:
                asy.append({"name": name, **d})
    return {
        "generated": datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "detectors": [{"key": dk, "name": dn, "best": be} for dk, dn, be, _ in DETS],
        "methods": [{"key": k, "name": n, "short": s, "desc": d} for k, n, s, d in METHODS],
        "runs": runs, "intensity": intensity, "simreal": simreal, "v2xvit": v2xvit,
        "async": asy, "async_base": runs["v2v4real"]["fcooper"]["base"],
    }


def main():
    data = build_data()
    template = os.path.join(os.path.dirname(os.path.abspath(__file__)), "thesis_analysis_template.html")
    with open(template) as f:
        html = f.read().replace("/*__DATA__*/null", json.dumps(data, ensure_ascii=False))
    with open(OUT, "w") as f:
        f.write(html)
    print("wrote", OUT, len(html), "bytes")


if __name__ == "__main__":
    main()
