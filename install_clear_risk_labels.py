from pathlib import Path
import ast, shutil
from datetime import datetime
p=Path(__file__).resolve().parent/'optivolt_lstm.py'
s=p.read_bytes().decode('utf-8-sig'); newline='\r\n' if '\r\n' in s else '\n'; s=s.replace('\r\n','\n')
start=s.index('        st.markdown("#### Risk Assessment — Warning and Breach Timing")')
end=s.index('\nelif nav_selection',start)
a=s[start:end]
if 'def _planning_risk_duration(' in a: print('Already updated.'); raise SystemExit(0)
anchor='        timing_rows = ['
assert a.count(anchor)==1
helper='''        def _planning_risk_duration(minutes):
            hours, mins = divmod(int(round(minutes)), 60)
            return f"{hours} hrs {mins:02d} mins" if hours else f"{mins} mins"

        st.caption("Durations are cumulative across the forecast window, not countdowns or necessarily continuous periods. Time at or above the warning threshold includes any time at or above grid capacity.")

'''
a=a.replace(anchor,helper+anchor,1)
for old,new in [('"First warning"','"First predicted warning"'),('"First breach"','"First predicted breach"'),('Total warning exposure','Total time at or above warning threshold'),('Total breach exposure','Total predicted breach duration'),('CAPACITY BREACH EXPOSURE','TOTAL PREDICTED BREACH DURATION'),('Warning exposure (minutes)','Time at or above warning threshold (minutes)'),('Breach exposure (minutes)','Predicted breach duration (minutes)'),('"Warning exposure"','"Time at or above warning threshold"'),('"Breach exposure"','"Predicted breach duration"'),('Warning exposure is','Total time at or above the warning threshold is'),('and breach exposure is','and predicted breach duration is'),('Forecast breach exposure is reduced','Predicted breach duration is reduced')]:
    a=a.replace(old,new)
for v in ('base_warning_minutes','scenario_warning_minutes','base_breach_minutes','scenario_breach_minutes'):
    a=a.replace('f"{'+v+'} min"','_planning_risk_duration('+v+')')
a=a.replace('f"{scenario_warning_minutes:,.0f} min", _duration_label(scenario_warning_minutes)','_planning_risk_duration(scenario_warning_minutes), "Cumulative forecast time"').replace('f"{scenario_breach_minutes:,.0f} min", _duration_label(scenario_breach_minutes)','_planning_risk_duration(scenario_breach_minutes), "Cumulative forecast time"')
updated=s[:start]+a+s[end:]; ast.parse(updated)
backup=p.with_name(p.name+'.'+datetime.now().strftime('%Y%m%d-%H%M%S')+'.bak'); shutil.copy2(p,backup)
p.write_bytes(updated.replace('\n',newline).encode('utf-8')); print('Updated:',p,'\nBackup:',backup)
