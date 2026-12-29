"""실행된 노트북의 해석 자리표시자(_(해석: key)_) 셀을 md_notes.json 내용으로 교체 (재실행 불필요)."""
import json, re, glob, nbformat
MD = json.load(open('md_notes.json'))
for f in sorted(glob.glob('notebooks/*.ipynb')):
    nb = nbformat.read(f, 4); n = 0
    for c in nb.cells:
        if c.cell_type == 'markdown':
            m = re.fullmatch(r'_\(해석: (\w+)\)_', c.source.strip())
            if m and m.group(1) in MD:
                c.source = MD[m.group(1)]; n += 1
    nbformat.write(nb, f)
    left = sum(1 for c in nb.cells if c.cell_type == 'markdown' and '_(해석:' in c.source)
    print(f, 'replaced', n, '| remaining placeholders', left)
