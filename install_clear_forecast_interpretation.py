from pathlib import Path
import ast, shutil
from datetime import datetime

p = Path(__file__).resolve().parent / 'optivolt_lstm.py'
old = p.read_bytes()
s = old.decode('utf-8-sig')
nl = '\r\n' if '\r\n' in s else '\n'
s = s.replace('\r\n', '\n')
anchor = '        with st.expander("Interpret these forecast results", expanded=False):'
marker = '            # Clear cumulative risk interpretation v1'
if marker in s:
    print('Already updated.'); raise SystemExit(0)
if s.count(anchor) != 1:
    raise SystemExit('Expected interpretation section not found uniquely. No changes made.')
start = s.index(anchor)
a = s.index('            st.markdown(\n', start)
b = s.index('            if scenario_headroom < 0:', a)
if 'capacity-breach exposure' not in s[a:b]:
    raise SystemExit('Unexpected interpretation content. No changes made.')
replacement = '''            # Clear cumulative risk interpretation v1
            def _interpret_duration(minutes):
                h, m = divmod(int(round(minutes)), 60)
                return f"{h} hrs {m} mins" if h else f"{m} mins"

            if scenario_warning_minutes == 0 and scenario_breach_minutes == 0:
                risk_text = "No warning periods or capacity breaches are predicted during the selected forecast period."
            else:
                risk_text = (
                    f"Total predicted time at or above the warning threshold: **{_interpret_duration(scenario_warning_minutes)}**. "
                    f"Total predicted breach duration: **{_interpret_duration(scenario_breach_minutes)}**. "
                    "These are cumulative durations, not countdowns. Warning duration includes any breach duration."
                )
            st.markdown(
                f"**Peak demand:** The planning scenario changes peak demand from **{base_peak:.1f} kW** "
                f"to **{scenario_peak:.1f} kW** ({peak_phrase}). "
                f"The planning peak occurs at **{planning_peak_time:%d %b %Y, %H:%M}**.\\n\\n"
                f"**Energy consumption:** Expected electricity consumption changes from **{base_energy_kwh:.1f} kWh** "
                f"to **{scenario_energy_kwh:.1f} kWh**.\\n\\n"
                f"**Available headroom:** Remaining forecast headroom changes from **{base_headroom:.1f} kW** "
                f"to **{scenario_headroom:.1f} kW**.\\n\\n"
                f"**Capacity risk:** {risk_text}"
            )
'''
s = s[:a] + replacement + s[b:]
old_action = '"**Planning action:** No threshold exposure is predicted for this scenario, "\n                        "but retain a margin for uncertainty and validate assumptions against measured demand."'
new_action = '"**Planning action:** Consider progressing the selected scenario, subject to historical risk assessment "\n                        "and independent capacity verification. Retain a margin for forecast uncertainty."'
s = s.replace(old_action,new_action,1)
method = '"capacity utilisation and remaining headroom."'
if s.count(method)==1:
    s=s.replace(method, '"capacity utilisation and remaining headroom. This scenario is derived from the saved baseline, "\n            "not a separately trained model; the comparison assesses operational impact, not relative model accuracy."',1)
ast.parse(s)
backup = p.with_name(p.name + '.' + datetime.now().strftime('%Y%m%d-%H%M%S-%f') + '.bak')
shutil.copy2(p, backup)
p.write_bytes((('\ufeff' if old.startswith(b'\xef\xbb\xbf') else '') + s.replace('\n',nl)).encode('utf-8'))
print('Updated:', p, '\nBackup:', backup)
