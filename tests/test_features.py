import numpy as np
import pandas as pd

from flowtrace.features.network import neighbour_stats, scatter_gather, temporal_cycles
from flowtrace.features.panel import Panel, _quick_out


def test_window_matches_brute_force():
    rng = np.random.default_rng(0)
    daily = rng.random((4, 70)).astype(np.float32)
    p = Panel(4, 70, {"x": daily}, {})
    got = p.window("x", 28)
    for w in range(10):
        end = 7 * w + 7
        np.testing.assert_allclose(got[:, w], daily[:, max(end - 28, 0):end].sum(axis=1), rtol=1e-5)
    prev = p.window("x", 14, offset_weeks=1)
    np.testing.assert_allclose(prev[:, 5], daily[:, 21:35].sum(axis=1), rtol=1e-5)


def test_quick_out_only_matches_recent_inflow():
    inflow = np.zeros((2, 10), np.float32)
    outflow = np.zeros((2, 10), np.float32)
    inflow[0, 1], outflow[0, 2] = 100, 90  # forwarded next day: matched
    inflow[1, 1], outflow[1, 8] = 100, 90  # held for a week: not matched
    m = _quick_out(inflow, outflow, hold_days=3)
    assert m[0].sum() == 90
    assert m[1].sum() == 0


def _edges(rows):
    return pd.DataFrame(rows, columns=["src", "dst", "day", "amount"])


def test_temporal_cycle_found_once():
    e = _edges([(1, 2, 0, 10_000), (2, 3, 2, 9_800), (3, 1, 4, 9_600), (5, 6, 1, 5_000)])
    cycles = temporal_cycles(e)
    assert len(cycles) == 1
    path, first, last = cycles[0]
    assert set(path) == {1, 2, 3} and (first, last) == (0, 4)


def test_temporal_cycle_respects_time_and_amount():
    backwards = _edges([(1, 2, 5, 10_000), (2, 3, 6, 9_800), (3, 1, 2, 9_600)])
    assert temporal_cycles(backwards) == [] or all(p[0] != 1 for p, _, _ in temporal_cycles(backwards))
    grows = _edges([(1, 2, 0, 10_000), (2, 3, 1, 20_000), (3, 1, 2, 30_000)])
    assert temporal_cycles(grows) == []
    too_slow = _edges([(1, 2, 0, 10_000), (2, 1, 30, 9_900)])
    assert temporal_cycles(too_slow) == []


def test_scatter_gather_counts_intermediates():
    rows = [(0, m, 10, 5_000) for m in (1, 2, 3, 4)] + [(m, 9, 12, 4_800) for m in (1, 2, 3, 4)]
    rows += [(20, 21, 10, 5_000), (21, 22, 30, 4_900)]  # relayed too late: ignored
    sg = scatter_gather(_edges(rows), n_accounts=30, n_weeks=6)
    assert sg["sg_as_source"][0, 1] == 4
    assert sg["sg_as_sink"][9, 1] == 4
    assert sg["sg_as_intermediate"][2, 1] == 4
    assert sg["sg_as_sink"][22].max() == 0
    assert sg["sg_as_sink"][9, 4] == 4 and sg["sg_as_sink"][9, 5] == 0  # four-week memory


def test_neighbour_stats_flow_weighted():
    links = pd.DataFrame({"account_id": [0, 0], "cp": [1, 2], "week": [3, 3], "amount": [300.0, 100.0]})
    values = np.zeros((3, 5), np.float32)
    values[1, 3], values[2, 3] = 1.0, 0.0
    out = neighbour_stats(links, values, "v")
    assert out.loc[0, "nbr_v_mean"] == 0.75
    assert out.loc[0, "nbr_v_max"] == 1.0


def test_feature_frame(study):
    f = study.fs.frame
    assert not f[["account_id", "week"]].duplicated().any()
    assert f["week"].min() >= study.mcfg.burn_in_weeks
    num = f[study.fs.feature_names].select_dtypes("number")
    assert np.isfinite(num.to_numpy()).all()
    assert f["y"].sum() > 0
    pos = f[f["y"] == 1]
    assert pos["in_vs_history"].median() > f.loc[f["y"] == 0, "in_vs_history"].median()
