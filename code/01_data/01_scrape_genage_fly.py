"""Download GenAge detail pages for every Drosophila gene (by GenAge ID) and parse
observation text, genetic manipulation, lifespan effect, longevity category.
Raw HTML kept in raw/genage/fly_detail_pages/. Output: raw/genage/genage_fly_details.csv"""
import csv, html, re, sys, time, subprocess, os, json
base = sys.argv[1] if len(sys.argv) > 1 else r'F:\Fly Longevity Gene Prediction\data'  # data/ directory
raw = os.path.join(base, 'raw/genage')
pages = os.path.join(raw, 'fly_detail_pages'); os.makedirs(pages, exist_ok=True)
rows = [r for r in csv.DictReader(open(os.path.join(raw, 'genage_models.csv'), encoding='utf-8')) if r['organism'] == 'Drosophila melanogaster']
def text(fragment):
    t = re.sub(r'<[^>]+>', ' ', fragment); return re.sub(r'\s+', ' ', html.unescape(t)).strip()
out = []
for r in rows:
    gid = r['GenAge ID']; fn = os.path.join(pages, f'{gid}.html')
    if not os.path.exists(fn) or os.path.getsize(fn) < 2000:
        subprocess.run(['curl', '-sSL', '-m', '60', '-o', fn, f'https://genomics.senescence.info/genes/details.php?id={gid}'], check=False)
        time.sleep(0.5)
    t = open(fn, encoding='utf-8', errors='replace').read()
    fields = {}
    for m in re.finditer(r'<dt[^>]*>(.*?)</dt>\s*<dd[^>]*>(.*?)</dd>', t, flags=re.S):
        k = text(m.group(1))
        if k and k not in fields: fields[k] = text(m.group(2))
    out.append({'genage_id': gid, 'symbol': r['symbol'], 'entrez_gene_id': r['entrez gene id'],
                'observations': fields.get('Observations', ''),
                'pct_change_text': fields.get('% change in avg or median lifespan', ''),
                'lifespan_effect': fields.get('Lifespan Effect', r['lifespan effect']),
                'genetic_manipulation': fields.get('Genetic Manipulation', ''),
                'longevity_category': fields.get('Longevity Category', r['longevity influence']),
                'avg_lifespan_change_max_obsv': r['avg lifespan change (max obsv)']})
with open(os.path.join(raw, 'genage_fly_details.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print(len(out), 'rows; missing manipulation:', sum(1 for o in out if not o['genetic_manipulation']))
