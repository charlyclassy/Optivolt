"""Run from the repository root. Back up and patch the existing app.py only."""
import ast
from pathlib import Path
import shutil
p=Path('app.py')
if not p.is_file() or not Path('optivolt_accessibility.py').is_file():
    raise SystemExit('Place both update files beside app.py and run from that directory.')
s=p.read_text(encoding='utf-8-sig')
marker='# OPTIVOLT_ACCESSIBILITY_V1'
if marker in s:
    raise SystemExit('Accessibility update already installed.')
tree=ast.parse(s)
# Insert immediately after the existing top-level page configuration.
anchors=[n for n in tree.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute) and n.value.func.attr=='set_page_config']
if len(anchors)!=1:
    raise SystemExit('Expected one top-level set_page_config call; no changes made.')
lines=s.splitlines(keepends=True)
lines.insert(anchors[0].end_lineno, '\n'+marker+'\nfrom optivolt_accessibility import apply_accessibility\napply_accessibility()\n')
new=''.join(lines)
ast.parse(new)
bak=Path('app.py.pre_accessibility.bak')
if bak.exists(): raise SystemExit('Backup already exists; no changes made.')
shutil.copy2(p,bak)
p.write_text(new,encoding='utf-8')
print('Updated app.py; backup:',bak)
