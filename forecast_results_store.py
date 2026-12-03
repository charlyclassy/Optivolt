"""Per-organisation, per-depot snapshot of the latest generated demand forecast.

Results are written only after successful inference. No inference happens when reading.
"""
import json
import hashlib
from html import escape
import os
from pathlib import Path
import pandas as pd


def forecast_reference(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def _session():
    import streamlit as st
    return st.session_state


def last_save_status():
    return _session().get('_ov_forecast_save_status', {'storage': 'local disk'})


def _path(depot):
    import depot_updates as dep
    return dep.depot_dir(depot) / 'latest_forecast.json'


def _key(depot):
    # The resolved path includes the organisation and depot scope.
    return str(_path(depot).resolve())


def save(depot, prediction, capacity, model_label, model_version=None, model_revision=None, dataset_revision=None):
    import math
    import tempfile
    series = pd.Series(prediction, dtype=float).sort_index()
    if series.empty or not all(math.isfinite(v) for v in series):
        raise ValueError('Cannot save empty or invalid forecast.')
    payload = {
        'depot': depot, 'model': model_label,
        'model_version': str(model_version or 'active'),
        'capacity_kw': float(capacity),
        'generated_at_utc': pd.Timestamp.now(tz='UTC').isoformat(),
        'timestamps': [pd.Timestamp(t).isoformat() for t in series.index],
        'demand_kw': [float(v) for v in series.to_numpy()],
    }
    if model_revision is not None:
        payload['model_revision'] = list(model_revision)
    if dataset_revision is not None:
        payload['dataset_revision'] = list(dataset_revision)
    state = _session()
    cache = dict(state.get('_ov_shared_forecasts', {}))
    cache[_key(depot)] = payload
    state['_ov_shared_forecasts'] = cache
    path = _path(depot)
    tmp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as handle:
            tmp = Path(handle.name)
            json.dump(payload, handle)
        os.replace(tmp, path)
        state['_ov_forecast_save_status'] = {'storage': 'local disk and browser session'}
    except OSError as exc:
        state['_ov_forecast_save_status'] = {'storage': 'browser session only', 'detail': str(exc)}
    finally:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    return payload


def load(depot):
    def valid(payload):
        return (isinstance(payload, dict) and payload.get('depot') == depot
                and bool(payload.get('timestamps'))
                and len(payload['timestamps']) == len(payload.get('demand_kw', [])))
    cached = _session().get('_ov_shared_forecasts', {}).get(_key(depot))
    disk = None
    try:
        candidate = json.loads(_path(depot).read_text(encoding='utf-8'))
        if valid(candidate):
            disk = candidate
    except (OSError, ValueError, KeyError, TypeError):
        pass
    candidates = [p for p in (cached, disk) if valid(p)]
    return max(candidates, key=lambda p: p.get('generated_at_utc', '')) if candidates else None


def render(depot, heading='Latest forecast results'):
    import streamlit as st
    import plotly.graph_objects as go
    payload = load(depot)
    st.subheader(heading)
    if not payload:
        st.info(f'No future demand forecast is saved for {depot}. The historical LSTM model and its evaluation results may still be available.')
        return False
    times = pd.to_datetime(payload['timestamps'])
    series = pd.Series(payload['demand_kw'], index=times)
    capacity = float(payload['capacity_kw'])
    exceed = int((series > capacity).sum())
    above_warning = int((series >= capacity * .8).sum())
    st.caption(f"{depot} · {payload['model']} · version {payload.get('model_version', 'active')} · generated {payload['generated_at_utc'][:16].replace('T',' ')} UTC")
    peak_at = series.idxmax()
    def duration(count):
        hours, minutes = divmod(count * 15, 60)
        return f'{hours} h {minutes:02d} min'

    shortfall = max(0., float(series.max()) - capacity)
    metrics = [
        ('Predicted peak', f'{series.max():.2f} kW', False),
        ('Grid capacity', f'{capacity:.2f} kW', False),
        ('Capacity shortfall', f'{shortfall:.2f} kW', bool(exceed)),
        ('Time above capacity', duration(exceed), bool(exceed)),
    ]
    cards = ''.join(
        f'<div class="ov-fc-metric"><div class="ov-fc-label">{escape(label)}</div>'
        f'<div class="ov-fc-value" style="color:{"#FECACA" if risk else "#FFFFFF"}">{escape(value)}</div></div>'
        for label, value, risk in metrics
    )
    st.markdown(
        '<style>.ov-fc-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin:12px 0}'
        '.ov-fc-metric{background:#153457;border:1px solid #355D8C;border-radius:16px;padding:20px;min-width:0;display:flex;flex-direction:column;justify-content:space-between;gap:12px}'
        '.ov-fc-grid .ov-fc-label{color:#A5E8E2!important;font-size:16px;line-height:1.4}'
        '.ov-fc-grid .ov-fc-value{font-size:clamp(22px,2.1vw,34px);font-weight:750;line-height:1.25;overflow-wrap:anywhere}'
        '@media(max-width:1100px){.ov-fc-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}'
        '@media(max-width:550px){.ov-fc-grid{grid-template-columns:1fr}}</style>'
        '<div class="ov-fc-grid">'+cards+'</div>', unsafe_allow_html=True)
    st.caption(f'Forecast peak: {peak_at:%d %b %Y at %H:%M} · Forecast window: {times.min():%d %b %Y %H:%M} to {times.max():%d %b %Y %H:%M}')
    if exceed:
        title, colour, bg = 'Capacity exceeded — predicted risk', '#991B1B', '#FEE2E2'
        detail = f'Projected demand exceeds the grid limit by up to {shortfall:.2f} kW, for {duration(exceed)} cumulatively.'
        action = 'Consider staggered charging, managed charging and a review of the configured grid capacity.'
    elif above_warning:
        title, colour, bg = 'Capacity warning predicted', '#92400E', '#FEF3C7'
        detail = f'Demand remains within capacity but reaches the 80% warning threshold for {duration(above_warning)} cumulatively.'
        action = 'Monitor busy charging periods and consider staggered charging.'
    else:
        title, colour, bg = 'Within planning limits', '#166534', '#DCFCE7'
        detail = 'Predicted demand stays below the 80% warning threshold.'
        action = 'Continue routine monitoring.'
    st.markdown(f'<div style="background:{bg};border:1px solid {colour};border-left:6px solid {colour};border-radius:14px;padding:18px 22px;margin:12px 0">'
                f'<div style="color:{colour}!important;font-size:21px;font-weight:750;margin-bottom:8px">{escape(title)}</div>'
                f'<div style="color:{colour}!important;line-height:1.6">{escape(detail)}</div>'
                f'<div style="color:{colour}!important;margin-top:8px"><strong style="color:{colour}!important">Recommended action:</strong> {escape(action)}</div>'
                f'<div style="color:{colour}!important;font-size:14px;margin-top:8px">Forecast estimate, not a measured overload.</div></div>', unsafe_allow_html=True)
    st.caption(f'Total predicted electricity use: {series.sum() * .25:.1f} kWh. Saved predictions, not live meter readings.')
    fig = go.Figure()
    upper = max(float(series.max()), capacity) * 1.12 if max(float(series.max()), capacity)>0 else 1
    if exceed:
        fig.add_hrect(y0=capacity, y1=upper, fillcolor='#FEE2E2', opacity=.45, line_width=0, layer='below')
    fig.add_scatter(x=series.index, y=series.values, mode='lines', name='Predicted demand', line=dict(color='#087F8C', width=3, shape='linear'))
    for level, label, color, dash in [(capacity, f'Grid capacity ({capacity:g} kW)', '#DC2626', 'dash'), (capacity*.8, f'Warning ({capacity*.8:g} kW)', '#D97706', 'dot')]:
        fig.add_scatter(x=[times.min(), times.max()], y=[level,level], mode='lines', name=label, line=dict(color=color,dash=dash,width=2), hoverinfo='skip')
    fig.add_scatter(x=[peak_at], y=[float(series.max())], mode='markers', name='Predicted peak', marker=dict(color='#087F8C',size=10,line=dict(color='white',width=2)), hovertemplate='Peak: %{y:.2f} kW<extra></extra>')
    fig.update_layout(title='Forecast demand and grid capacity', height=430, font=dict(size=15,color='#14243B'), paper_bgcolor='#FFFFFF', plot_bgcolor='#F7FAFF',
                      margin=dict(l=60,r=25,t=65,b=90), xaxis_title='Date and time', yaxis_title='Demand (kW)',
                      legend=dict(orientation='h',y=-.23,x=0), xaxis=dict(gridcolor='#E2E8F0',range=[times.min(),times.max()]),
                      yaxis=dict(gridcolor='#E2E8F0',range=[min(0,float(series.min())),upper]), hovermode='x unified')
    st.plotly_chart(fig, use_container_width=True)
    st.caption('Original 15-minute predictions joined by straight lines. Exposure duration is cumulative, not necessarily continuous.')
    with st.expander('Compare with recent observed demand', expanded=False):
        try:
            import depot_updates as dep
            recent = dep.observations(depot).sort_values('timestamp').tail(96*7)
            if not recent.empty:
                observed_peak = float(recent['demand_kw'].max())
                st.caption(f'Latest {len(recent):,} available observations: peak {observed_peak:.2f} kW; forecast peak {series.max():.2f} kW. Different periods — a plausibility check, not an accuracy test.')
                if series.max() > observed_peak:
                    st.warning('Forecast peak exceeds the recent observed peak. Review model reliability and input data before relying on this estimate.')
                observed_fig = go.Figure(go.Scatter(x=recent['timestamp'], y=recent['demand_kw'], mode='lines', name='Observed demand', line=dict(color='#475569',shape='linear')))
                observed_fig.update_layout(template='plotly_white',height=320,yaxis_title='Demand (kW)',xaxis_title='Recorded date and time',margin=dict(l=55,r=20,t=25,b=55))
                st.plotly_chart(observed_fig,use_container_width=True)
            else:
                st.info('No recent observations available.')
        except (OSError, ValueError, KeyError, TypeError):
            st.info('Recent observations are unavailable for this depot.')
    table = pd.DataFrame({'Date and time':times, 'Predicted demand (kW)':series.values.round(2),
                          'Grid capacity status':['Exceeded' if v>capacity else 'Within limit' for v in series.values]})
    with st.expander('Forecast values and grid capacity', expanded=False):
        st.dataframe(table, hide_index=True, use_container_width=True, height=370,
                     column_config={'Date and time':st.column_config.DatetimeColumn('Date and time',format='DD MMM YYYY, HH:mm'),
                                    'Predicted demand (kW)':st.column_config.NumberColumn('Predicted demand (kW)',format='%.2f'),
                                    'Grid capacity status':st.column_config.TextColumn('Grid status')})
    st.download_button('Download forecast CSV', table.to_csv(index=False), file_name=f'{depot.replace(" ","_")}_forecast.csv', mime='text/csv')
    return True
