from pathlib import Path
import ast
import shutil

path = Path(__file__).resolve().parent / 'optivolt_lstm.py'
source = path.read_text(encoding='utf-8-sig')
marker = '        # Optional interpretation: keep the comparison table visible by default.'
if 'from planning_summary import render_summary' in source:
    print('Planning summary already installed.')
    raise SystemExit(0)
if source.count(marker) != 1:
    raise SystemExit('Expected insertion point not found exactly once. No changes made.')
insert = '''        from planning_summary import render_summary
        _summary_conditions = []
        for _label, _value, _unit in [
            ("Fleet demand growth", scenario_growth_pct, "%"),
            ("Additional site load", scenario_fixed_load_kw, " kW"),
            ("Peak coincidence uplift", scenario_coincidence_pct, "%"),
            ("Managed charging reduction", scenario_reduction_pct, "%"),
            ("Flexible charging", flexible_pct, "%"),
            ("Charging time shift", shift_hours, " hours"),
        ]:
            if _value != 0:
                _summary_conditions.append(f"{_label}: {_value:g}{_unit}")
        if stress_enabled and stress_uplift_pct > 0:
            _summary_conditions.append(f"Temporary surge: {stress_uplift_pct:g}% for {stress_duration_hours:g} hours from +{stress_start_hour:g}h")
        if cap_enabled:
            _summary_conditions.append(f"Peak-period load cap: {scenario_load_cap_kw:g} kW")
        render_summary(st, baseline=base_peak, peak=scenario_peak,
                       capacity=planning_threshold, warning=warning_threshold,
                       warning_minutes=scenario_warning_minutes, breach_minutes=scenario_breach_minutes,
                       conditions=_summary_conditions, energy_delta=energy_delta,
                       shifted_energy=shifted_beyond_horizon_kwh, capped_energy=capped_energy_kwh)

'''
updated = source.replace(marker, insert + marker)
ast.parse(updated)
backup = path.with_name(path.name + '.before_planning_summary.bak')
if not backup.exists(): shutil.copy2(path, backup)
path.write_text(updated, encoding='utf-8')
print('Planning summary installed. Backup:', backup.name)
