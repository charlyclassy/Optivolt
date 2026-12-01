"""Run beside optivolt_lstm.py to install scoped Admin button contrast."""
from pathlib import Path
import ast
import shutil
p = Path('optivolt_lstm.py')
marker = '# OPTIVOLT_ADMIN_CONTRAST_V2'
source = p.read_text(encoding='utf-8-sig')
if marker in source:
    raise SystemExit('Admin contrast V2 already installed.')
keys = ['apply_org_settings','apply_depot_alert_settings','apply_forecast_display','apply_data_validation','apply_retrain_defaults','clear_forecast_cache','reload_model_resources','reset_editable_settings','reset_session_default']
for key in keys:
    if key not in source:
        raise SystemExit(f'Expected admin control missing: {key}. No changes made.')
# High specificity, no dependency on the stMain element or tag name.
base = ':is(' + ','.join('.st-key-'+k for k in keys) + ')'
base = base * 5
css = ''
for state,bg,fg,border in [('not(:disabled):not([aria-disabled="true"])','#174b85','#ffffff','#174b85'),('is(:disabled,[aria-disabled="true"])','#e2e8f0','#334155','#94a3b8')]:
    sel = base+' button:'+state
    css += f'{sel} {{background:{bg}!important;background-image:none!important;border:1px solid {border}!important;color:{fg}!important;-webkit-text-fill-color:{fg}!important;opacity:1!important;}}\n'
    css += f'{sel} * {{color:{fg}!important;-webkit-text-fill-color:{fg}!important;opacity:1!important;}}\n'
new = source + '\n\n'+marker+'\nst.markdown('+repr('<style>'+css+'</style>')+', unsafe_allow_html=True)\n'
ast.parse(new)
backup = p.with_name(p.name+'.pre_admin_contrast_v2.bak')
if backup.exists():
    raise SystemExit('Backup already exists; no changes made.')
shutil.copy2(p,backup)
p.write_text(new,encoding='utf-8')
print('Admin contrast V2 installed. Backup:',backup)
