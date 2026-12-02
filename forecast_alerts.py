"""Forecast-based capacity monitoring, using the shared saved forecast."""
import numpy as np
import pandas as pd
import streamlit as st
import depot_updates as dep
import forecast_results_store as store
from html import escape


def evaluate_snapshot(payload):
    times = pd.DatetimeIndex(pd.to_datetime(payload['timestamps']))
    demand = np.asarray(payload['demand_kw'], dtype=float)
    if not len(times) or len(times)!=len(demand) or not np.isfinite(demand).all() or times.hasnans or times.has_duplicates or not times.is_monotonic_increasing:
        raise ValueError('Invalid saved forecast readings.')
    capacity, warning = dep.configured_thresholds(payload['depot'])
    interval = .25
    series = pd.Series(demand,index=times)
    breach = demand > capacity
    warn = demand >= warning
    peak = float(demand.max())
    return dict(series=series,capacity=capacity,warning=warning,peak=peak,peak_time=series.idxmax(),headroom=capacity-peak,utilisation=100*peak/capacity,breaches=int(breach.sum()),warnings=int(warn.sum()),breach_hours=float(breach.sum()*interval),warning_hours=float(warn.sum()*interval),first_warning=times[np.flatnonzero(warn)[0]] if warn.any() else None,first_breach=times[np.flatnonzero(breach)[0]] if breach.any() else None)


def panel(title, groups, note='', subtitle='', dark=True):
    """Isolated responsive HTML; global Streamlit CSS cannot recolour it."""
    import streamlit.components.v1 as components
    def e(value): return escape(str(value))
    bg, fg, muted, tile = ('#163456','#ffffff','#d5e5f5','#21466c') if dark else ('#f3f7fc','#163456','#40516d','#ffffff')
    blocks = []
    for heading, items in groups:
        fields = ''.join(f'<div class="field"><div class="label">{e(k)}</div><div class="value">{e(v)}</div></div>' for k,v in items)
        blocks.append(f'<section><div class="group">{e(heading)}</div>{fields}</section>')
    markup = f"""<!doctype html><html><head><meta name="viewport" content="width=device-width, initial-scale=1"><style>
    *{{box-sizing:border-box}} body{{margin:0;font:15px Arial,sans-serif;color:{fg};overflow-wrap:anywhere}}
    main{{background:{bg};border:1px solid #a9c0d9;border-radius:16px;padding:18px}}
    h2{{font-size:23px;margin:0 0 8px;color:{fg}}} p{{margin:8px 0;line-height:1.45;color:{muted}}}
    .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,200px),1fr));gap:12px;margin-top:12px}}
    section{{background:{tile};border:1px solid #91abc5;border-top:3px solid #36bfc1;border-radius:12px;padding:14px;min-width:0}}
    .group{{font-weight:700;font-size:17px;margin-bottom:8px}} .group:empty{{display:none}}
    .field+.field{{margin-top:12px}} .label{{color:{muted};font-size:14px;margin-bottom:5px}} .value{{color:{fg};font-size:19px;font-weight:700;line-height:1.3}}
    </style></head><body><main><h2>{e(title)}</h2><p>{e(subtitle)}</p><div class="grid">{''.join(blocks)}</div><p>{e(note)}</p></main>
    <script>function resize(){{window.parent.postMessage({{isStreamlitMessage:true,type:'streamlit:setFrameHeight',height:document.body.scrollHeight+4}},'*')}} new ResizeObserver(resize).observe(document.body);window.addEventListener('load',resize);resize();</script></body></html>"""
    components.html(markup, height=220 + max((len(items) for _,items in groups), default=0)*65, scrolling=True)


def cards(items):
    panel('Forecast indicators', [('', [item]) for item in items])


def render(selected=None):
    st.title('System Alerts & Capacity Monitoring')
    st.caption('Forecast-based capacity risks, not live meter alerts.')
    names=dep.visible_depots()
    if not names:
        st.info('No visible depots.'); return
    last=st.session_state.get('dw_forecast_depot')
    name=selected if selected in names else st.selectbox('Depot',names,index=names.index(last) if last in names else 0,key='ov_alerts_depot_distinct')
    payload=store.load(name)
    if not payload:
        st.info('Generate a forecast in Demand Prediction first.'); return
    try:
        r=evaluate_snapshot(payload)
    except (ValueError,TypeError,KeyError) as exc:
        st.error(f'Unable to assess saved forecast: {exc}'); return
    s=r['series']
    status = 'Capacity exceedance predicted' if r['breaches'] else 'Capacity warning predicted' if r['warnings'] else 'No predicted capacity alerts'
    panel(f'{name} — Capacity monitoring', [('', [(label,value)]) for label,value in [('Breach intervals',r['breaches']),('Warning-level intervals',r['warnings']),('Peak headroom',f"{r['headroom']:.2f} kW"),('Peak utilisation',f"{r['utilisation']:.1f}%")]], note=status, subtitle=f"{payload['model']} · {s.index[0]:%d %b %Y %H:%M} – {s.index[-1]:%d %b %Y %H:%M}")
    def first(value): return value.strftime('%d %b %Y %H:%M') if value is not None else 'Not projected'
    panel('Alert register', [(title,[('Threshold',f"{r[threshold]:g} kW"),('Intervals',r[count]),('Total hours',f"{r[hours]:g}"),('First predicted occurrence',first(r[when]))]) for title,threshold,count,hours,when in [('Warning','warning','warnings','warning_hours','first_warning'),('Capacity exceedance','capacity','breaches','breach_hours','first_breach')]], note='Warning counts include breach intervals. Durations are cumulative 15-minute intervals, not necessarily continuous.',dark=False)
    if r['warnings']:
        with st.expander('Predicted alert intervals',expanded=True):
            flagged=s[s>=r['warning']]
            st.dataframe(pd.DataFrame({'Timestamp':flagged.index,'Demand (kW)':flagged.values,'Status':np.where(flagged.values>r['capacity'],'Breach','Warning')}),hide_index=True,use_container_width=True)
    panel('Recommended action', [], subtitle='Consider staggering flexible charging and reviewing peak demand against configured capacity.' if r['warnings'] else 'No immediate intervention is indicated by this forecast. Continue routine monitoring.', note='Thresholds reflect current Depot Setup. Forecasts are estimates and may miss actual breaches. Forecast reference: '+store.forecast_reference(payload))
