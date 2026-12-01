from html import escape


def render_summary(st, *, baseline, peak, capacity, warning, warning_minutes, breach_minutes, conditions, energy_delta, shifted_energy=0, capped_energy=0):
    headroom = capacity - peak
    if peak >= capacity or breach_minutes > 0:
        color = '#FCA5A5'
        status = 'Forecast capacity exceeded' if peak > capacity else 'Forecast capacity limit reached'
        action = 'Review the scenario before proceeding. Consider reducing growth or coincident charging, increasing managed charging, or investigating additional grid capacity.'
    elif peak >= warning or warning_minutes > 0:
        color = '#FFD28A'
        status = 'Within forecast capacity — reduced headroom'
        action = 'Consider phased expansion and review flexible charging and peak management to improve the operating margin.'
    else:
        color = '#86EFAC'
        status = 'Positive forecast headroom'
        action = 'Consider progressing the selected scenario subject to capacity verification. Continue monitoring demand and retain feasible charging controls.'
    change = peak - baseline
    change_text = f'{abs(change):.1f} kW {"higher" if change > 0 else "lower"} than baseline' if abs(change) > 1e-8 else 'unchanged from baseline'
    margin = f'{headroom:.1f} kW of forecast headroom remains' if headroom >= 0 else f'forecast demand exceeds capacity by {-headroom:.1f} kW'
    summary = f'The combined conditions produce a peak of {peak:.1f} kW ({change_text}); {margin}. Forecast warning exposure is {warning_minutes:.0f} minutes and breach exposure is {breach_minutes:.0f} minutes. Forecast-window energy changes by {energy_delta:+.1f} kWh.'
    notes = []
    if shifted_energy > 0: notes.append(f'{shifted_energy:.2f} kWh is shifted beyond the forecast window.')
    if capped_energy > 0: notes.append(f'{capped_energy:.2f} kWh suppressed by the load cap must be delivered later or elsewhere.')
    if notes: action += ' ' + ' '.join(notes)
    active = ' · '.join(conditions) or 'No additional planning conditions selected.'
    st.markdown(f'''<div style="background:#10294B;border:1px solid #365C84;border-left:5px solid {color};border-radius:16px;padding:20px;margin:14px 0;color:#FFFFFF;line-height:1.55;">
<div style="font-size:1.25rem;font-weight:800;color:#FFFFFF !important;">Planning Results Summary</div>
<div style="font-weight:700;color:{color} !important;margin:8px 0;">{escape(status)}</div>
<div style="color:#C7DCEF !important;font-size:.9rem;">Selected planning conditions</div><div style="color:#FFFFFF !important;">{escape(active)}</div>
<div style="margin-top:12px;color:#FFFFFF !important;">{escape(summary)}</div>
<div style="border-top:1px solid #496786;margin:14px 0;"></div><div style="color:#8EE8DE !important;font-weight:800;">Recommended action</div>
<div style="color:#FFFFFF !important;">{escape(action)}</div><div style="color:#FFD28A !important;margin-top:8px;font-size:.9rem;">Review historical peak-demand risk and independently verify available capacity before committing to expansion. Forecast headroom is indicative.</div></div>''', unsafe_allow_html=True)
