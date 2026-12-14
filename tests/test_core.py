import os
import sys
from pathlib import Path

import numpy as np

from dgbench import config, experiments, graphs, stats
from dgbench.cache import Cache, key_of

ROOT = Path(__file__).resolve().parent.parent


def test_profiles_load():
    for name in config.PROFILES:
        assert config.load(name)["name"] == name


def test_cache_roundtrip_and_merge(tmp_path):
    c = Cache(tmp_path / "a")
    job = {"kind": "x", "a": 1}
    c.put(key_of(job), dict(job, v=np.float32(0.5)))
    assert c.get(key_of(job))["v"] == 0.5
    c.export(tmp_path / "e.zip")
    d = Cache(tmp_path / "b")
    assert d.merge(tmp_path / "e.zip") == 1 and d.has(key_of(job))


def test_graph_helpers():
    rng = np.random.default_rng(0)
    e = graphs.erdos_renyi(12, rng)
    deg = np.bincount(np.ravel(e), minlength=12)
    r = graphs.rand_degree(e, rng)
    assert len(r) == len(e) and (np.bincount(np.ravel(r), minlength=12) == deg).all()
    assert graphs.kron_reduce([(0, 1), (1, 2)], 3, np.array([True, False, True])) == [(0, 1)]
    pr = graphs.precision_recall_graph(e, 12, 0.5, 1.0, rng)
    assert set(e) <= set(pr) and len(pr) == 2 * len(e)


def test_stats():
    t = stats.nb_ttest(np.array([0.1, 0.12, 0.09, 0.11]), 0.0)
    assert t["lo"] > 0 and t["p"] < 0.05
    assert np.allclose(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert stats.random_effects([0.1, 0.2], [0.05, 0.05])["k"] == 2


def test_verification_samples_whole_settings():
    a = dict(kind="tep_net", phase="main", model="attn", graph="process", m=7, rep=0, fold=1, W=10, enc="linear", cfg=3)
    b = dict(a, model="gcn", graph="none", rep=1, fold=4, cfg=0)
    assert experiments.setting_key(a) == experiments.setting_key(b)
    assert experiments.setting_key(a) != experiments.setting_key(dict(a, m=14))


def test_e8_full_fraction_reuses_e10_keys():
    assert experiments._frac(1.0) == {} and experiments._frac(0.5) == {"frac": 0.5}


def test_power_hop_metric_follows_class_order():
    from dgbench.domains import power

    net = power._net("case33")
    lc, ncls = power.line_classes("case33", net)
    near = power._case33_near()
    assert near.shape == (ncls, ncls) and near[0].sum() == 1
    for l, c in lc.items():
        for l2, c2 in lc.items():
            share = bool({net.line.at[l, "from_bus"], net.line.at[l, "to_bus"]} & {net.line.at[l2, "from_bus"], net.line.at[l2, "to_bus"]})
            assert near[c, c2] == share


def test_launchers_use_unix_newlines(tmp_path):
    from dgbench import launchers

    for p in launchers.write(tmp_path, "smoke", "E1"):
        assert b"\r\n" not in p.read_bytes()


def test_notebook_payload_is_up_to_date():
    sys.path.insert(0, str(ROOT / "tools"))
    import build_notebook

    nb = __import__("json").loads(build_notebook.NOTEBOOK.read_text(encoding="utf-8"))
    _, old = build_notebook.embedded(nb)
    assert build_notebook._files(old) == build_notebook._files(build_notebook.payload())


def test_paths_follow_profile_change(monkeypatch):
    from dgbench import env

    saved = {k: os.environ.get(k) for k in ("DGB_OUT_DIR", "DGB_DATA_DIR", "DGB_OUT_DIR_AUTO", "DGB_DATA_DIR_AUTO", "DGB_PROFILE")}
    try:
        for k in saved:
            os.environ.pop(k, None)
        env.paths.cache_clear()
        os.environ["DGB_PROFILE"] = "smoke"
        monkeypatch.chdir(Path(os.environ.get("TMP", ".")))
        first = env.paths().out
        os.environ["DGB_PROFILE"] = "standard"
        env.reset_paths()
        assert env.paths().out.name == "standard" and first.name == "smoke"
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        env.paths.cache_clear()


def test_version_single_source():
    import tomllib

    import dgbench

    assert dgbench.__version__ == tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


def test_derfault_partial_download_not_complete(tmp_path):
    from dgbench.domains import derfault

    (tmp_path / "DERfaults_measurements.csv").write_text("sampleid\n1\n")
    assert not derfault._complete(tmp_path)
    (tmp_path / derfault.COMPLETE).touch()
    assert derfault._complete(tmp_path)