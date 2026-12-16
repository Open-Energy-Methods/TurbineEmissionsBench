"""Fetch the original public source archive; reject unexpected bytes."""
from pathlib import Path
import hashlib,json,urllib.request
ROOT=Path(__file__).resolve().parent
def main():
    m=json.loads((ROOT/'data/source_manifest.json').read_text())
    p=ROOT/'data/uci551_original.zip'
    raw=p.read_bytes() if p.exists() else urllib.request.urlopen(m['source_download'],timeout=90).read()
    if hashlib.sha256(raw).hexdigest()!=m['original_zip_sha256']:
        raise ValueError('UCI archive SHA-256 mismatch; review provenance')
    p.write_bytes(raw)
    print('Verified original archive',m['original_zip_sha256'])
if __name__=='__main__':main()
