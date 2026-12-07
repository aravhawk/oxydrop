#!/usr/bin/env python3
"""Build and test a self-contained arXiv source package.

Usage from repository root: python paper/make_arxiv_package.py
Output: paper/build/oxydrop-arxiv.tar.gz and the unpacked test tree in
paper/build/arxiv_src. Every figure is copied into the package and TeX paths are
rewritten, so the bundle compiles from its own root without ../ dependencies.
"""
from __future__ import annotations
import os, re, shutil, subprocess, tarfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]; PAPER=ROOT/'paper'; BUILD=PAPER/'build'; DST=BUILD/'arxiv_src'
MAIN='OxyDrop_paper.tex'
if DST.exists(): shutil.rmtree(DST)
(DST/'figures').mkdir(parents=True)
(DST/'tables').mkdir()
tex=(PAPER/MAIN).read_text()
# Copy every included graphic under a flat figures/ directory and rewrite paths.
seen={}
def copy_graphic(match):
    widthpart,path=match.group(1),match.group(2)
    src=(PAPER/path).resolve() if not path.startswith('../') else (PAPER/path).resolve()
    if not src.exists():
        raise FileNotFoundError(f'{path} -> {src}')
    name=src.name
    if name in seen and seen[name]!=src:
        raise ValueError(f'figure basename collision: {name}')
    seen[name]=src
    shutil.copy2(src,DST/'figures'/name)
    return '\\includegraphics'+widthpart+'{figures/'+name+'}'
tex=re.sub(r'\\includegraphics(\[[^]]*\])?\{([^}]+)\}',copy_graphic,tex)
(DST/MAIN).write_text(tex)
for name in ['numbers.tex','oxydrop_ieee_refs.bib','IEEEtran.bst']:
    src=PAPER/name
    if not src.exists():
        # IEEEtran.bst is part of standard TeX Live; resolve it for bundle self-containment.
        if name=='IEEEtran.bst':
            res=subprocess.check_output(['kpsewhich','IEEEtran.bst'],text=True).strip()
            src=Path(res)
        if not src.exists(): raise FileNotFoundError(name)
    shutil.copy2(src,DST/name)
for f in (PAPER/'tables').glob('*.tex'):
    shutil.copy2(f,DST/'tables'/f.name)
# Include the final bibliography as well as its source. arXiv can use either path.
bbl=PAPER/'OxyDrop_paper.bbl'
if bbl.exists(): shutil.copy2(bbl,DST/'OxyDrop_paper.bbl')
# Compile from the package root exactly as arXiv would.
env=os.environ.copy(); env['TEXINPUTS']=str(DST)+':'
cmd=['latexmk','-g','-pdf','-interaction=nonstopmode','-halt-on-error',MAIN]
res=subprocess.run(cmd,cwd=DST,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env,timeout=180)
(DST/'compile.log').write_text(res.stdout)
if res.returncode:
    print(res.stdout[-4000:])
    raise SystemExit(res.returncode)
out=BUILD/'oxydrop-arxiv.tar.gz'
if out.exists(): out.unlink()
with tarfile.open(out,'w:gz') as tar:
    for f in sorted(DST.rglob('*')):
        if f.is_file() and f.name not in {'compile.log'} and f.name != 'OxyDrop_paper.pdf' and f.suffix not in {'.aux','.log','.out','.fls','.fdb_latexmk','.blg','.synctex'}:
            tar.add(f,f.relative_to(DST))
final=PAPER/'oxydrop-arxiv.tar.gz'
shutil.copy2(out,final)
print('wrote',final,'and verified compilation in',DST)
