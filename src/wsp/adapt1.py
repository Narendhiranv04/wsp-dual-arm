"""ADAPT-1: does a repaired C2 coupling adapt to perturbations it was never fitted or accepted on?
(pre-registered in docs/03_METHOD.md before any run).

Each setting (held arm, stage trigger, hold length) is one `wsp.comp1 run` file with the original and the sealed edits;
this module scores the registered per-setting criteria and the adaptivity classification. Nothing is fitted."""
import argparse
import json
import os

from . import comp1 as C1

MIN_ORIGINAL_DROPS = 0.20   # a setting tests repair only where the original drops the cube this often


def setting(res):
    t = res.get("trigger") or f"stage:{res['stage']}"
    t = f"s{t.split(':')[1]}" if t.startswith("stage:") else t.replace(":", "-")
    return f"{res['held_arm']}_{t}_{res['hold_s']:g}s"


def score(files, edits=("E05", "E03")):
    out = {"settings": {}, "classification": {}}
    for f in files:
        res = json.load(open(f))
        arm, per = res["held_arm"], {k: C1._per_seed(v["rows"], res["held_arm"]) for k, v in res["conditions"].items()}
        o = per["original"]
        od = sum(x["drop"] for x in o.values()) / max(len(o), 1)
        row = {"original_drop_rate": round(od, 3), "n": len(o), "tests_repair": od >= MIN_ORIGINAL_DROPS, "edits": {}}
        for e in edits:
            if e not in per:
                continue
            d = {m: C1._paired(o, per[e], m) for m in ("held", "drop", "sham", "nominal")}
            lo, hi = (lambda m: d[m]["ci95"][0]), (lambda m: d[m]["ci95"][1])
            d["repair"] = bool(row["tests_repair"] and hi("drop") is not None and hi("drop") < 0
                               and lo("held") is not None and lo("held") > 0)
            d["preserved"] = all(lo(m) is not None and lo(m) > -C1.NI_MARGIN for m in ("sham", "nominal"))
            row["edits"][e] = d
        out["settings"][setting(res)] = row
    for e in edits:
        tested = {k: v["edits"][e] for k, v in out["settings"].items() if e in v["edits"] and v["tests_repair"]
                  and k.startswith("left_")}
        trained = [k for k in tested if k == "left_s2_1s"]
        novel = [k for k in tested if k != "left_s2_1s"]
        rep = [k for k in novel if tested[k]["repair"]]
        cls = ("untestable" if not novel else "adaptive" if len(rep) == len(novel)
               else "partly adaptive" if rep else "setting-specific")
        out["classification"][e] = {"novel_settings_tested": novel, "repaired": rep, "reference_setting": trained,
                                    "class": cls, "preserved_everywhere": all(v["preserved"] for v in tested.values())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r = score(a.files)
    tmp = a.out + ".tmp"
    json.dump(r, open(tmp, "w"), indent=1, default=float)
    os.replace(tmp, a.out)
    print(json.dumps(r["classification"], default=float))


if __name__ == "__main__":
    main()
