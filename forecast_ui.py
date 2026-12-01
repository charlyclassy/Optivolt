"""Presentation helpers; no forecast calculations or storage changes."""
from html import escape
import streamlit as st

def cards(items):
    body=''.join(f'<div class="ovui-card"><div class="ovui-label">{escape(str(k))}</div><div class="ovui-value">{escape(str(v))}</div></div>' for k,v in items)
    st.markdown('<style>.ovui-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin:12px 0}@media(max-width:900px){.ovui-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:550px){.ovui-grid{grid-template-columns:1fr}}.ovui-card{background:#17365d!important;border:1px solid #41699b;border-top:4px solid #5b91ff;border-radius:16px;padding:20px;min-width:0}.ovui-card .ovui-label{color:#dceaff!important;-webkit-text-fill-color:#dceaff!important;font-size:.95rem}.ovui-card .ovui-value{color:#fff!important;-webkit-text-fill-color:#fff!important;font-size:clamp(1.3rem,2.3vw,2rem);font-weight:800;overflow-wrap:anywhere;margin-top:12px}</style><div class="ovui-grid">'+body+'</div>',unsafe_allow_html=True)

def panel(title, message, tone='blue'):
    accent={'blue':'#8ee8de','normal':'#86efac','warning':'#fcd34d','critical':'#fda4af'}.get(tone,'#8ee8de')
    st.markdown(f'<div style="background:#102b50!important;border-left:5px solid {accent};border-radius:14px;padding:20px;margin:12px 0"><div style="color:{accent}!important;-webkit-text-fill-color:{accent}!important;font-size:1.2rem;font-weight:800">{escape(str(title))}</div><div style="color:#fff!important;-webkit-text-fill-color:#fff!important;line-height:1.6;margin-top:10px">{escape(str(message))}</div></div>',unsafe_allow_html=True)

def table(frame, height=420):
    headers=''.join(f'<th>{escape(str(c))}</th>' for c in frame.columns)
    rows=[]
    for row in frame.itertuples(index=False,name=None):
        cells=[]
        for col,val in zip(frame.columns,row):
            text=str(val)
            if col=='Capacity Status':
                text,fg,bg={'Breach':('Critical','#991b1b','#fee2e2'),'Warning':('Warning','#854d0e','#fef3c7'),'Within warning threshold':('Normal','#166534','#dcfce7')}.get(text,(text,'#17365d','#e2e8f0'))
                cells.append(f'<td><span style="background:{bg};color:{fg}!important;-webkit-text-fill-color:{fg}!important;border-radius:8px;padding:4px 9px;font-weight:700">{escape(text)}</span></td>')
            else:
                cells.append(f'<td>{escape(text)}</td>')
        rows.append('<tr>'+''.join(cells)+'</tr>')
    st.markdown(f'<style>.ovui-table{{overflow:auto;max-height:{int(height)}px;border:1px solid #cbdcf0;border-radius:14px;margin:10px 0 18px}}.ovui-table table{{width:100%;border-collapse:separate;border-spacing:0;font-size:.94rem}}.ovui-table th{{position:sticky;top:0;background:#17365d!important;color:#fff!important;-webkit-text-fill-color:#fff!important;z-index:1;text-align:left;padding:13px}}.ovui-table td{{color:#17365d!important;-webkit-text-fill-color:#17365d!important;padding:11px 13px;border-bottom:1px solid #dbe5f0;background:#fff}}.ovui-table tr:nth-child(even) td{{background:#f0f5fc}}</style><div class="ovui-table"><table><thead><tr>{headers}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>',unsafe_allow_html=True)


def empty_forecast(depot, page):
    panel(f'{page} · Awaiting demand forecast', f'{depot}: no saved forecast is available. Capacity risk has not been assessed.')
    cards([('Selected depot', depot), ('Forecast status', 'Awaiting forecast'), ('Capacity assessment', 'Not assessed')])
    st.caption('Generate a forecast for this depot in Demand Prediction, then return here. A saved forecast may be lost after a cloud restart.')
    st.markdown('**Next step:** Select **Demand Prediction** in the sidebar.')


def assessment(peak, capacity, warning_minutes, breach_minutes, depot=None):
    tone = '#991b1b' if breach_minutes else '#854d0e' if warning_minutes else '#166534'
    status = 'Capacity limit reached or exceeded' if breach_minutes else 'Capacity warning predicted' if warning_minutes else 'No capacity warning predicted'
    advice = 'Review staggered charging and verify grid capacity.' if breach_minutes else 'Monitor busy periods and consider staggered charging.' if warning_minutes else 'Continue routine monitoring.'
    def duration(minutes):
        hours, mins = divmod(int(minutes), 60)
        return f'{hours} h {mins:02d} min' if hours else f'{mins} min'
    items = [('Predicted peak', f'{peak:.2f} kW'), ('Grid capacity', f'{capacity:.2f} kW'), ('Warning threshold (80%)', f'{capacity * .8:.2f} kW'), ('Remaining headroom', f'{capacity-peak:.2f} kW'), ('At or above warning threshold', duration(warning_minutes)), ('At or above grid capacity', duration(breach_minutes))]
    tiles = ''.join(f'<div class="ov-assess-tile"><div>{escape(label)}</div><strong>{escape(value)}</strong></div>' for label, value in items)
    subtitle = escape(str(depot)) if depot else 'Electricity demand forecast'
    st.markdown(f"""<style>
    .ov-assess {{border:1px solid #cbdcf0;border-radius:16px;overflow:hidden;background:#edf3fa;margin:8px 0 14px}}
    .ov-assess-head {{background:#17365b!important;padding:16px 20px;color:white!important;-webkit-text-fill-color:white!important;font-size:1.25rem;font-weight:800}}
    .ov-assess-head small {{display:block;font-size:.85rem;font-weight:400;color:#dceaff!important;-webkit-text-fill-color:#dceaff!important}}
    .ov-assess-body {{padding:16px;display:grid;gap:12px}}
    .ov-assess-status {{background:white;border-left:5px solid {tone};border-radius:10px;padding:12px;color:{tone}!important;-webkit-text-fill-color:{tone}!important;font-weight:750}}
    .ov-assess-grid {{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:10px}}
    .ov-assess-tile {{background:white;border:1px solid #cbdcf0;border-radius:10px;padding:12px;min-width:0}}
    .ov-assess-tile div,.ov-assess-note {{color:#43566d!important;-webkit-text-fill-color:#43566d!important;font-size:.88rem}}
    .ov-assess-tile strong {{display:block;color:#17365b!important;-webkit-text-fill-color:#17365b!important;font-size:1.35rem;margin-top:5px}}
    .ov-assess-note {{background:white;border-radius:10px;padding:12px;line-height:1.5}}
    </style><div class="ov-assess"><div class="ov-assess-head">Forecast Capacity Assessment<small>{subtitle}</small></div><div class="ov-assess-body"><div class="ov-assess-status">{status}</div><div class="ov-assess-grid">{tiles}</div><div class="ov-assess-note">{advice} Exposure times are cumulative; warning exposure includes breach exposure. Forecasts are estimates, not measurements. Recursive predictions can miss daily peaks; check model reliability before operational decisions.</div></div></div>""", unsafe_allow_html=True)
