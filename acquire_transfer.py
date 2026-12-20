"""Fetch the two checksum-pinned new state/year files."""
import hashlib,json,shutil,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def acquire(root=ROOT):
    root=Path(root);reg=json.loads((root/'data/benchmarks/v04_transfer_protocol.json').read_text())
    out=root/'data/external';out.mkdir(parents=True,exist_ok=True)
    records=[]
    for src in reg['sources']:
        f=out/src['file'];url=f"https://zenodo.org/records/{src['record']}/files/{src['file']}?download=1"
        if not f.exists():
            tmp=f.with_suffix('.part')
            try:
                request=urllib.request.Request(url,headers={'User-Agent':'TurbineEmissionsBench research reproducibility/0.4'})
                with urllib.request.urlopen(request,timeout=60) as response,tmp.open('wb') as dst:shutil.copyfileobj(response,dst)
                if hashlib.md5(tmp.read_bytes()).hexdigest()!=src['md5']:raise ValueError(f'Publisher MD5 mismatch: {tmp}')
                tmp.replace(f)
            finally:tmp.unlink(missing_ok=True)
        b=f.read_bytes()
        if hashlib.md5(b).hexdigest()!=src['md5']:raise ValueError(f'Publisher MD5 mismatch: {f}')
        records.append(dict(**src,url=url,bytes=len(b),sha256=hashlib.sha256(b).hexdigest()))
        print(f"PASS {f.name} {len(b)} bytes {records[-1]['sha256']}")
    (out/'transfer_receipt.json').write_text(json.dumps(records,indent=2)+'\n')
    return records
if __name__=='__main__':acquire()
