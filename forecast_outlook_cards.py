"""Read-only isolated forecast cards; no changes to inference or evaluation."""
from html import escape
import math


def _metric(label, value, color='#ffffff'):
    return f'<div><div class="label">{escape(label)}</div><div class="value" style="color:{color}">{escape(str(value))}</div></div>'


def _render(title, body, height):
    from streamlit.components.v1 import html
    html('''<!doctype html><html><head><meta charset="utf-8"><style>
    *{box-sizing:border-box}body{margin:0;font:15px/1.45 Arial,sans-serif;color:#fff}
    article{background:#17365d;border:1px solid #41658c;border-top:4px solid #3478f6;border-radius:14px;padding:16px}
    h2{font-size:20px;margin:0 0 8px}.label,.sub{color:#d5e6fa;font-size:14px}.value{font-size:25px;font-weight:750;margin-top:4px}
    .grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin:12px 0}
    hr{border:0;border-top:1px solid #496786;margin:12px 0}.note{color:#ffd28a;margin-top:6px}.bar{height:12px;background:#496786;border-radius:10px;overflow:hidden}
    @media(max-width:400px){.value{font-size:21px}article{padding:12px}}
    </style></head><body><article><h2>'''+escape(title)+'</h2>'+body+'</article></body></html>', height=height, scrolling=True)


def _number(record, key, fmt):
    try:
        x=float(record[key]); return format(x,fmt) if math.isfinite(x) else 'Unavailable'
    except (KeyError, TypeError, ValueError):
        return 'Unavailable'


def _breach_assessment(record):
    try:
        tp, fn, fp = (float(record[k]) for k in ('risk_tp', 'risk_fn', 'risk_fp'))
        cap = float(record['risk_capacity_kw'])
        if not all(math.isfinite(n) and n >= 0 and n.is_integer() for n in (tp, fn, fp)) or not math.isfinite(cap) or cap <= 0:
            raise ValueError('Invalid evaluation counts')
    except (KeyError, TypeError, ValueError, OverflowError):
        return 'Capacity-breach detection evidence unavailable. Verify capacity independently.', '#d5e6fa'
    suffix = f' (historical {cap:g} kW threshold).'
    if tp + fn == 0:
        return 'No actual breach instances in evaluation; detection sensitivity could not be assessed' + suffix, '#d5e6fa'
    if tp == 0:
        return 'Historical capacity breaches were not detected' + suffix + ' Use historical risk assessment and independent capacity checks.', '#ffd28a'
    if fn or fp:
        return 'Historical breach detection was imperfect' + suffix + ' Review missed breaches and false alerts in Model Performance.', '#ffd28a'
    return 'All evaluated breach instances detected without false alerts' + suffix + ' Verify future capacity independently.', '#86efac'


def render_reliability(long, base, risk, indirect, hours, saved=None):
    # Require matching combined evidence for counts and metrics.
    record = risk if base and risk else {}
    mae = _number(record,'test_mae_kw','.2f')
    points = _number(record,'risk_evaluated_points',',.0f')
    windows = _number(record,'test_windows',',.0f')
    scope = 'Historical evaluation against observed electricity demand'
    if all(v != 'Unavailable' for v in (mae, points, windows)):
        evidence = f'The model has undergone historical evaluation across {windows} forecasting windows, covering {points} predictions, with an average absolute prediction error of {mae} kW.'
    else:
        evidence = 'Matching historical evaluation figures are incomplete or unavailable.'
    horizon = '30 days' if long else '72 hours'
    window_label = 'Evaluation windows'
    if saved:
        metrics = saved.get('candidate_metrics') or {}
        baseline = saved.get('baseline_metrics' if long else 'previous_day_baseline_metrics') or {}
        mae = _number(metrics, 'MAE (kW)', '.3f')
        points = _number(metrics, 'Observations', ',.0f')
        if long:
            windows = _number(saved, 'test_windows', ',.0f')
        else:
            horizon = '15 minutes (one-step)'
            window_label = 'Held-out observations'
            windows = _number(saved, 'heldout_rows', ',.0f')
            if points == 'Unavailable': points = windows
        scope = 'Saved held-out evaluation · model ' + str(saved.get('version', ''))
        evidence = f'Historical MAE: {mae} kW.' if mae != 'Unavailable' else 'Historical MAE was not recorded.'
        try:
            m, b = float(metrics['MAE (kW)']), float(baseline['MAE (kW)'])
            if math.isfinite(m) and math.isfinite(b) and b > 0:
                change = (b-m)/b*100
                evidence += f' Baseline MAE: {b:.3f} kW; {abs(change):.1f}% {"lower" if change >= 0 else "higher"} error than baseline.'
        except (KeyError, TypeError, ValueError): pass
        if not long:
            evidence += ' One-step evaluation does not validate recursive or hybrid forecast accuracy.'
        else:
            evidence += ' Overlapping evaluation windows count forecast instances, not unique timestamps.'
    application = ('Supports long-term electricity demand forecasting, fleet growth scenario analysis and exploratory capacity planning.' if long else 'Supports short-term electricity demand forecasting and exploratory operational planning.')
    if indirect and not saved:
        scope = 'Historical LSTM evaluation against observed electricity demand (LSTM component only)'
    body = ('<div class="sub">'+escape(scope)+'</div><div class="grid">'
            +_metric('Average prediction error (MAE)',mae+' kW' if mae!='Unavailable' else mae)
            +_metric('Evaluated predictions',points)+_metric('Evaluation horizon',horizon)
            +_metric(window_label,windows)+'</div><hr>'
            +'<strong style="color:#8ce3da">Historical forecasting evidence</strong>'
            +'<p>'+escape(evidence)+'</p><hr>'
            +'<strong style="color:#8ce3da">Forecasting application</strong><p>'+escape(application)+'</p>')
    _render(('LSTM 2' if long else 'LSTM 1')+' · Forecast Reliability',body,540 if saved else (460 if indirect else 440))


def render_outlook(name, peak, capacity, risk, method):
    if not math.isfinite(peak) or not math.isfinite(capacity) or capacity <= 0:
        return
    headroom=capacity-peak; spare=headroom/capacity*100; utilisation=peak/capacity*100
    color='#ffd28a' if peak>=capacity*.8 else '#86efac'
    status='Forecast reaches or exceeds planning capacity' if peak>=capacity else 'Forecast approaches planning capacity' if peak>=capacity*.8 else 'Forecast demand within planning capacity'
    risk = risk or {}
    observed = risk.get('observed_peak_kw')
    profile = risk.get('peak_kw')
    historical_metrics = '<div class="grid">'+_metric('Historical observed peak',f'{observed:.2f} kW' if observed is not None else 'Unavailable')+_metric('Historical 95th-percentile peak',f'{profile:.2f} kW' if profile is not None else 'Unavailable')+'</div>'
    if not risk.get('available'):
        note='Historical profile unavailable; no assurance of capacity safety.'
    else:
        note=('Potential historical peak-demand risk indicated. ' if risk['flagged'] else 'No threshold exceedance in supported historical profile slots. ')+f"Coverage: {risk['supported']:,}/{risk['total']:,} forecast intervals. Review before fleet expansion."
    body=f'<strong style="color:{color}">{status}</strong><div class="grid">'+_metric('Forecast headroom',f'{headroom:.2f} kW',color)+_metric('Spare forecast capacity',f'{spare:.1f}%',color)+_metric('Forecast peak',f'{peak:.2f} kW')+_metric('Planning capacity',f'{capacity:.2f} kW')+f'</div><div class="bar"><div style="width:{max(0,min(100,utilisation)):.2f}%;height:100%;background:{color}"></div></div><hr><strong>Supplementary historical risk assessment</strong>{historical_metrics}<div class="note">{escape(note)}</div><hr><div class="sub">Forecasting method: {escape(method)} · Automatic selection</div><div class="sub">Forecast headroom is indicative, not guaranteed spare capacity.</div>'
    _render(name+' – Capacity Outlook',body,490)
