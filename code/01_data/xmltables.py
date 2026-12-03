"""Print tables from a JATS full-text XML: python3 xmltables.py file.xml [table_index] [max_rows]"""
import re, html, sys
t = open(sys.argv[1]).read()
tw = re.findall(r'<table-wrap[^>]*>.*?</table-wrap>', t, re.S)
cell = lambda c: re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', '', c))).strip()
idx = [int(sys.argv[2])] if len(sys.argv) > 2 else range(len(tw))
mx = int(sys.argv[3]) if len(sys.argv) > 3 else 15
for i in idx:
    print('### table', i, cell((re.search(r'<caption>(.*?)</caption>', tw[i], re.S) or [0, ''])[1])[:150])
    for r in re.findall(r'<tr[^>]*>(.*?)</tr>', tw[i], re.S)[:mx]:
        print(' | '.join(cell(c) for c in re.findall(r'<t[dh][^>]*>(.*?)</t[dh]>', r, re.S)))
