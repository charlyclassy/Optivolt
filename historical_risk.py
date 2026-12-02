"""Historical risk screen, separate from demand prediction."""
import pandas as pd
import numpy as np


def historical_risk_profile(history, target_times, capacity):
    targets = pd.DatetimeIndex(target_times)
    result = dict(available=False, peak_kw=None, observed_peak_kw=None, flagged=0, supported=0, total=len(targets))
    if not len(targets):
        return result
    h = history[['timestamp', 'demand_kw']].copy()
    h['timestamp'] = pd.to_datetime(h.timestamp, errors='coerce')
    h['demand_kw'] = pd.to_numeric(h.demand_kw, errors='coerce')
    h = h.dropna().drop_duplicates('timestamp', keep='last')
    h = h[(h.timestamp < targets.min()) & (h.demand_kw >= 0) & np.isfinite(h.demand_kw)]
    if len(h):
        result['observed_peak_kw'] = float(h.demand_kw.max())
    h['weekday'] = h.timestamp.dt.dayofweek
    h['slot'] = h.timestamp.dt.hour * 4 + h.timestamp.dt.minute // 15
    groups = h.groupby(['weekday', 'slot']).demand_kw
    profile = groups.quantile(.95).where(groups.count() >= 20)
    keys = pd.MultiIndex.from_arrays([targets.dayofweek, targets.hour * 4 + targets.minute // 15], names=['weekday','slot'])
    values = profile.reindex(keys)
    valid = values.dropna()
    if len(valid):
        result.update(available=True, peak_kw=float(valid.max()), flagged=int((valid >= capacity).sum()), supported=len(valid))
    return result
