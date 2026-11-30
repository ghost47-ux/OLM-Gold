from types import SimpleNamespace

import numpy as np
import pandas as pd

from olm.evaluation.baselines import fit_ar1_bundle, fit_ar1_pairs


def _arrays(start, end, minutes):
    ts = pd.date_range(start, end, freq=f"{minutes}min", tz="UTC").tz_convert(None).to_numpy()
    weekend = pd.DatetimeIndex(ts).day_of_week >= 5
    coords = np.zeros((len(ts), 4), dtype=np.float64)
    coords[~weekend] = np.random.default_rng(7).normal(size=(int((~weekend).sum()), 4))
    coords[weekend] = 1e6
    return SimpleNamespace(ts=ts, coords=coords)


def test_fit_ar1_bundle_respects_weekday_only_filter():
    start = "2026-03-20 00:00"; end = "2026-03-23 00:00"
    bundle = SimpleNamespace(
        boundaries={"train_end": "2026-03-23 00:00:00+00:00"},
        meta={"train_filter": "weekday_only"},
        train=SimpleNamespace(arrays={
            "15min": _arrays(start, end, 15),
            "5min": _arrays(start, end, 5),
        }),
    )
    fitted = fit_ar1_bundle(bundle)
    for key, minutes in (("15min", 15), ("5min", 5)):
        arrays = bundle.train.arrays[key]
        ts = arrays.ts
        contiguous = (ts[1:] - ts[:-1]) == np.timedelta64(minutes, "m")
        weekday = (pd.to_datetime(ts[:-1], utc=True).day_of_week < 5) & (pd.to_datetime(ts[1:], utc=True).day_of_week < 5)
        mask = contiguous & weekday & (ts[1:] < np.datetime64("2026-03-23T00:00:00"))
        expected = fit_ar1_pairs(arrays.coords[:-1][mask], arrays.coords[1:][mask])
        assert np.allclose(fitted[key][0], expected[0])
        assert np.allclose(fitted[key][1], expected[1])