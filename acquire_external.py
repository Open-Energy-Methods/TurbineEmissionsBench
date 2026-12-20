"""Download the fixed EDGI-hosted EPA CAMPD records and verify publisher MD5."""
import hashlib, json, urllib.request, shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def acquire(root=ROOT):
    root=Path(root); registry=json.loads((root/'data/benchmarks/v03_external_registry.json').read_text())
    out=root/'data/external';out.mkdir(parents=True,exist_ok=True)
    records=[]
    for src in registry['sources']:
        f=out/src['file']; url=f"https://zenodo.org/records/{src['record']}/files/{src['file']}?download=1"
        if not f.exists():
            tmp=f.with_suffix('.part')
            try:
                request=urllib.request.Request(url,headers={'User-Agent':'TurbineEmissionsBench research reproducibility/0.3'})
                with urllib.request.urlopen(request,timeout=60) as response,tmp.open('wb') as dest:shutil.copyfileobj(response,dest)
                if hashlib.md5(tmp.read_bytes()).hexdigest()!=src['md5']:raise ValueError(f'Publisher MD5 mismatch: {tmp}')
                tmp.replace(f)
            finally:tmp.unlink(missing_ok=True)
        b=f.read_bytes()
        if hashlib.md5(b).hexdigest()!=src['md5']:raise ValueError(f'Publisher MD5 mismatch: {f}')
        records.append(dict(**src,url=url,bytes=len(b),sha256=hashlib.sha256(b).hexdigest()))
        print(f"PASS {f.name} {len(b)} bytes {records[-1]['sha256']}")
    (out/'source_receipt.json').write_text(json.dumps(records,indent=2)+'\n')
if __name__=='__main__':acquire()
