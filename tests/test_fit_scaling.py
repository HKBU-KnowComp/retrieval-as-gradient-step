import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.fit_scaling import equivalent_params, main, parse_cell  # noqa: E402


def test_parse_cell_skips_other_stores_and_variants():
    assert parse_cell("runs/rt2B_r20M_s0/baselines_s4B.json") == ("rt2B_r20M_s0", 4e9)
    assert parse_cell("runs/rt2B_r20M_s0/baselines_sx2B.json") is None
    assert parse_cell("runs/rt_param_r20M/baselines_s400M_stream32.json") is None


def _cell(root, run, size, N, seed, tag, none, arm):
    d = os.path.join(root, run)
    os.makedirs(d, exist_ok=True)
    json.dump({"size": size, "n_nonemb": N, "seed": seed}, open(os.path.join(d, "config.json"), "w"))
    sl = {"nll": {"none": none, "bma_docs+knn": arm}}
    json.dump({"methods": {"exact": {"slices": {"fineweb_val__fineweb": sl}}}},
              open(os.path.join(d, f"baselines_{tag}.json"), "w"))


def test_fit_recovers_a_known_parametric_law_and_gain_law(tmp_path):
    E, A, alpha, g, beta, gamma = 2.0, 40.0, 0.25, 0.02, 0.3, 0.1
    stores = {"s20M": 2e7, "s100M": 1e8, "s400M": 4e8}
    for size, N in (("r20M", 2e7), ("r40M", 4e7), ("r85M", 8.5e7), ("r150M", 1.5e8)):
        L0 = E + A * N ** -alpha
        for seed in (0, 1):
            for tag, S in stores.items():
                G = g * S ** beta * N ** -gamma
                _cell(tmp_path, f"m_{size}_s{seed}", size, N, seed, tag, L0, L0 - G)
    out = tmp_path / "fit.json"
    main(["--cells", str(tmp_path / "*" / "baselines_s*.json"), "--out", str(out)])
    r = json.load(open(out))
    assert abs(r["parametric"]["alpha"] - alpha) < 0.02
    assert abs(r["gain"]["beta"] - beta) < 1e-6 and abs(r["gain"]["gamma"] - gamma) < 1e-6
    cell = next(c for c in r["cells"] if c["size"] == "r20M" and c["S"] == 4e8)
    assert cell["seeds"] == 2 and cell["param_multiplier"] > 1
    par = r["parametric"]
    assert abs(equivalent_params(E + A * 1e8 ** -alpha, par) / 1e8 - 1) < 0.05
