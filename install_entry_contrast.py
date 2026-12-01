CSS = '<style>\n/* Optivolt accessible action controls; scoped to actual action widgets. */\n[data-testid="stApp"] :is([data-testid="stButton"],[data-testid="stDownloadButton"],[data-testid="stFormSubmitButton"]) button:not(:disabled):not([aria-disabled="true"]):is(#ov-contrast-override,button),\n[data-testid="stApp"] :is([data-testid="stButton"],[data-testid="stDownloadButton"],[data-testid="stFormSubmitButton"]) button:not(:disabled):not([aria-disabled="true"]):is(#ov-contrast-override,button) * {\n color:#ffffff!important;-webkit-text-fill-color:#ffffff!important;opacity:1!important;text-shadow:none!important;\n}\n[data-testid="stApp"] :is([data-testid="stButton"],[data-testid="stDownloadButton"],[data-testid="stFormSubmitButton"]) button:not(:disabled):not([aria-disabled="true"]):is(#ov-contrast-override,button) {\n background:#174b85!important;background-image:none!important;border:1px solid #174b85!important;filter:none!important;\n}\n[data-testid="stApp"] :is([data-testid="stButton"],[data-testid="stDownloadButton"],[data-testid="stFormSubmitButton"]) button:is(:disabled,[aria-disabled="true"]):is(#ov-contrast-override,button),\n[data-testid="stApp"] :is([data-testid="stButton"],[data-testid="stDownloadButton"],[data-testid="stFormSubmitButton"]) button:is(:disabled,[aria-disabled="true"]):is(#ov-contrast-override,button) * {\n color:#334155!important;-webkit-text-fill-color:#334155!important;opacity:1!important;text-shadow:none!important;\n}\n[data-testid="stApp"] :is([data-testid="stButton"],[data-testid="stDownloadButton"],[data-testid="stFormSubmitButton"]) button:is(:disabled,[aria-disabled="true"]):is(#ov-contrast-override,button) {\n background:#e2e8f0!important;background-image:none!important;border:1px solid #94a3b8!important;filter:none!important;box-shadow:none!important;\n}\n[data-testid="stApp"] .ov-model-summary:is(#ov-contrast-override,.ov-model-summary),\n[data-testid="stApp"] .ov-model-summary:is(#ov-contrast-override,.ov-model-summary) * {color:#f7faff!important;-webkit-text-fill-color:#f7faff!important;opacity:1!important;}\n[data-testid="stApp"] .ov-model-summary:is(#ov-contrast-override,.ov-model-summary) {background:#17365d!important;}\n[data-testid="stApp"] .ov-model-summary:is(#ov-contrast-override,.ov-model-summary) > div:nth-child(3) {background:#21466f!important;}\n[data-testid="stApp"] .ov-model-summary:is(#ov-contrast-override,.ov-model-summary) > div:nth-child(4) {color:#ffd28a!important;-webkit-text-fill-color:#ffd28a!important;}\n</style>'
from pathlib import Path
import ast
import shutil

p = Path(__file__).resolve().parent / "app.py"
s = p.read_text(encoding="utf-8-sig")
marker = "# OPTIVOLT_CONTRAST_ENTRY_V3"
if marker in s:
    print("Already installed")
else:
    tree = ast.parse(s)
    matches = [n for n in tree.body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == "run" and isinstance(n.value.func.value, ast.Name) and n.value.func.value.id == "current"]
    if len(matches) != 1:
        raise SystemExit("Cannot locate unique current.run() in app.py; no changes made.")
    lines = s.splitlines(keepends=True)
    lines.insert(matches[0].lineno-1, marker + "\n" + "st.markdown(" + repr(CSS) + ", unsafe_allow_html=True)\n")
    updated = "".join(lines)
    compile(updated, str(p), "exec")
    shutil.copy2(p, p.with_name("app.py.contrast-backup"))
    p.write_text(updated, encoding="utf-8")
    print("Updated app.py. Commit app.py and optivolt_lstm.py; do not commit the backup.")
