from pathlib import Path
import shutil

path = Path(__file__).resolve().with_name('app.py')
source = path.read_text(encoding='utf-8')
old = '        if st.button("Sign out", icon=":material/logout:", width="stretch"):'
new = '''        st.markdown("""<style>
[data-testid="stApp"] [data-testid="stSidebar"] .st-key-optivolt_sign_out button:not(:disabled),
[data-testid="stApp"] [data-testid="stSidebar"] .st-key-optivolt_sign_out button:not(:disabled) * {
    color:#17365d!important;-webkit-text-fill-color:#17365d!important;opacity:1!important;
}
[data-testid="stApp"] [data-testid="stSidebar"] .st-key-optivolt_sign_out button:not(:disabled) {
    background:#f8fafc!important;background-image:none!important;border:1px solid #cbd5e1!important;
}
</style>""", unsafe_allow_html=True)
        if st.button("Sign out", icon=":material/logout:", width="stretch", key="optivolt_sign_out"):'''
if new in source:
    print('Sign out contrast already updated.')
elif source.count(old) != 1:
    raise SystemExit('Sign out button differs from expected source. No changes made.')
else:
    updated = source.replace(old, new)
    compile(updated, str(path), 'exec')
    backup = path.with_name('app.before_signout_contrast.py.bak')
    if not backup.exists(): shutil.copy2(path, backup)
    path.write_text(updated, encoding='utf-8')
    print('Sign out contrast updated; backup:', backup.name)
