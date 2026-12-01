import pathlib,json,hashlib
P=pathlib.Path(__file__).resolve().parent;m=json.loads((P/'PARTS_MANIFEST.json').read_text());out=P/m['archive']
assert not out.exists(),'Preserve existing archive; use an empty directory'
h=hashlib.sha256()
with out.open('wb') as f:
 for item in m['parts']:
  b=(P/item['name']).read_bytes();assert len(b)==item['bytes'] and hashlib.sha256(b).hexdigest()==item['sha256'],item['name'];f.write(b);h.update(b)
assert out.stat().st_size==m['archive_bytes'] and h.hexdigest()==m['archive_sha256'];print('PASS',out.name,h.hexdigest())
