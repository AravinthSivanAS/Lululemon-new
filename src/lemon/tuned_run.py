"""Run the existing hierarchical workflow with the tuned LightGBM parameters into an isolated folder (original run untouched)."""
import json

from lemon import hierarchical as hc

ROOT = hc.ROOT

if __name__ == "__main__":
    t = json.load(open(ROOT / "Data" / "experiments" / "tuning" / "tuned_params.json"))
    keys = ("num_leaves", "max_depth", "n_estimators", "learning_rate", "objective")
    ov = tuple((k, t["tuned_params"][k]) for k in keys if t["tuned_params"][k] != t["v3_params"][k])
    m = hc.ForecastManifest(out_dir=ROOT / "Data" / "experiments" / "hierarchical_forecasting_tuned", param_overrides=ov)
    r = hc.run(m)
    print(ov); print(r["V"][["check_id", "result"]].result.value_counts().to_dict() if "check_id" in r["V"] else r["V"].head())
    print(r["V"][r["V"].result != "PASS"].to_string())
