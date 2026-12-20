"""Read publisher metadata and checksum fixed CT/RI bytes; no model input inspection."""
import hashlib,json,urllib.request,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def request(url):
    return urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'TurbineEmissionsBench research reproducibility/0.5'}),timeout=120)
def acquire(root=ROOT,metadata_only=False):
    root=Path(root)
    reg=json.loads((root/'data/benchmarks/v05_tail_protocol.json').read_text())
    out=root/'data/external';out.mkdir(parents=True,exist_ok=True)
    names=[f'emissions-hourly-{reg["year"]}-{s.lower()}.csv' for s in reg['unseen_states']]
    pin=root/'data/benchmarks/v05_source_pins.json'
    if pin.exists():
        records=json.loads(pin.read_text())
    else:
        with request('https://zenodo.org/api/records/'+str(reg['source_record'])) as resp:meta=json.load(resp)
        files={f['key']:f for f in meta['files']}
        records=[]
        for state,name in zip(reg['unseen_states'],names):
            f=files[name];assert f['checksum'].startswith('md5:')
            records.append(dict(state=state,year=reg['year'],record=reg['source_record'],file=name,md5=f['checksum'][4:],publisher_bytes=f['size']))
    if [r['file'] for r in records]!=names or [r['state'] for r in records]!=reg['unseen_states'] or any(r['year']!=reg['year'] or r['record']!=reg['source_record'] for r in records):raise ValueError('Fixed source mismatch')
    if metadata_only:
        (out/'tail_metadata.json').write_text(json.dumps(records,indent=2)+'\n');print(json.dumps(records));return records
    if not pin.exists():raise ValueError('Pin publisher metadata before downloading')
    receipts=[]
    for src in records:
        f=out/src['file'];url=f'https://zenodo.org/records/{src["record"]}/files/{src["file"]}?download=1'
        def verify(path):
            with path.open('rb') as b: md5=hashlib.file_digest(b,'md5').hexdigest()
            if md5!=src['md5'] or path.stat().st_size!=src['publisher_bytes']:raise ValueError(f'Publisher metadata mismatch: {path}')
        if not f.exists():
            tmp=f.with_suffix('.part')
            try:
                with request(url) as r,tmp.open('wb') as b:shutil.copyfileobj(r,b)
                verify(tmp);tmp.replace(f)
            finally:tmp.unlink(missing_ok=True)
        verify(f)
        with f.open('rb') as b:h=hashlib.file_digest(b,'sha256').hexdigest()
        receipts.append(dict(**src,sha256=h,url=url));print(f'PASS {f.name} {h}')
    (out/'tail_receipt.json').write_text(json.dumps(receipts,indent=2)+'\n')
    return receipts
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--metadata-only',action='store_true');args=p.parse_args();acquire(metadata_only=args.metadata_only)
