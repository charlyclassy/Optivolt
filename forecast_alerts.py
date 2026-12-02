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


def cards(items):
    html = ''.join(f'<div style="background:#17365d;border-radius:14px;padding:18px;min-width:0"><div style="color:#dce9fa!important;-webkit-text-fill-color:#dce9fa!important;font-size:15px">{escape(label)}</div><div style="color:#fff!important;-webkit-text-fill-color:#fff!important;font-size:27px;font-weight:700;margin-top:8px">{escape(value)}</div></div>' for label,value in items)
    st.markdown('<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px">'+html+'</div>',unsafe_allow_html=True)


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
    st.caption(f"{name} · {payload['model']} · {s.index[0]:%d %b %Y %H:%M} – {s.index[-1]:%d %b %Y %H:%M} · Ref {store.forecast_reference(payload)}")
    if r['breaches']:
        st.error('Capacity exceedance predicted. Review charging schedules and available capacity.')
    elif r['warnings']:
        st.warning('Capacity warning predicted. Review busy charging periods.')
    else:
        st.success('No predicted capacity alerts. Continue routine monitoring.')
    cards([('Breach intervals',str(r['breaches'])),('Warning-level intervals',str(r['warnings'])),('Peak headroom',f"{r['headroom']:.2f} kW"),('Peak utilisation',f"{r['utilisation']:.1f}%")])
    st.subheader('Alert register')
    st.dataframe(pd.DataFrame([['Warning',f"{r['warning']:g} kW",r['warnings'],r['warning_hours'],r['first_warning']],['Capacity exceedance',f"{r['capacity']:g} kW",r['breaches'],r['breach_hours'],r['first_breach']]],columns=['Alert type','Threshold','Intervals','Total hours','First predicted occurrence']),hide_index=True,use_container_width=True)
    st.caption('Warning counts include breach intervals. Durations are cumulative 15-minute intervals, not necessarily continuous.')
    if r['warnings']:
        with st.expander('Predicted alert intervals',expanded=True):
            flagged=s[s>=r['warning']]
            st.dataframe(pd.DataFrame({'Timestamp':flagged.index,'Demand (kW)':flagged.values,'Status':np.where(flagged.values>r['capacity'],'Breach','Warning')}),hide_index=True,use_container_width=True)
    st.subheader('Recommended action')
    st.write('Consider staggering flexible charging and reviewing peak demand against configured capacity.' if r['warnings'] else 'No immediate intervention is indicated by this forecast. Continue routine monitoring.')
    st.caption('Thresholds reflect current Depot Setup. Forecasts are estimates and may miss actual breaches.')
