"""Generate frozen off-grid direct chemistry truth with pinned CombustionBench code."""
from __future__ import annotations
import argparse,hashlib,json,subprocess,sys,urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from physical_bridge import ROOT,digest,protocol as bridge_protocol,load_upstream,nox_rate,REPORT,heating_values
P=ROOT/'data/benchmarks/v10_surrogate_protocol.json'
KEYS=['p_bar','h2_vol_pct','phi_primary','air_mass_per_primary','specific_UA_W_per_kg_K','quench_ms']
def protocol():
    p=json.loads(P.read_text())
    assert p['protocol']=='TEB-v0.10-conditional-surrogate-v1'
    for k in ('training','alternative'):
        a=p[k];assert digest(ROOT/a['projection'])==a['projection_sha256'],k
    d=p['design'];assert digest(ROOT/d['path'])==d['sha256']
    assert digest(ROOT/'data/benchmarks/v09_physical_bridge_protocol.json')==p['v09_protocol_sha256']
    return p
def creck_source(p,cache):
    cache=Path(cache).resolve();cache.mkdir(parents=True,exist_ok=True)
    spec=p['alternative']['source']
    for name,r in spec['source_files'].items():
        f=cache/name
        if not f.exists():
            with urllib.request.urlopen(r['url'],timeout=90) as u:raw=u.read(r['bytes']+1)
            f.write_bytes(raw)
        raw=f.read_bytes()
        assert len(raw)==r['bytes'] and hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()==r['git_blob_sha1'] and digest(f)==r['sha256'],name
    out=cache/'CRECK159.yaml'
    if out.exists():out.unlink()
    cmd=[sys.executable,'-m','cantera.ck2yaml','--input=kinetics.CHEMKIN.CKI','--thermo=thermo.CHEMKIN.CKT','--output=CRECK159.yaml']
    res=subprocess.run(cmd,cwd=cache,capture_output=True,text=True,timeout=180);(cache/'conversion.log').write_text(res.stdout+'\n'+res.stderr)
    if res.returncode:raise RuntimeError('CRECK strict conversion failed: '+res.stderr[-2500:])
    import cantera as ct
    g=ct.Solution(str(out));assert (g.n_species,g.n_reactions)==(159,2459)
    for pressure in (5e5,20e5):
        for T in (700,1000,1500,2000,2500):
            g.TP=T,pressure;g.set_equivalence_ratio(.55,{'CH4':.7,'H2':.3},{'O2':.21,'N2':.79})
            assert np.isfinite(g.forward_rate_constants).all() and np.isfinite(g.net_production_rates).all()
    raw=out.read_bytes().splitlines(keepends=True)
    assert sum(line.startswith(b'date: ') for line in raw)==1
    normalized=hashlib.sha256(b''.join(line for line in raw if not line.startswith(b'date: '))).hexdigest()
    return out,dict(canonical_without_conversion_date_sha256=normalized,source_sha256={k:v['sha256'] for k,v in spec['source_files'].items()},converted_sha256=digest(out),species=g.n_species,reactions=g.n_reactions,finite_rate_probes=10)
def generate(upstream,cache,out):
    p=protocol();ct,q,m,r,n=load_upstream(upstream,bridge_protocol())
    for file,h in p['upstream_files_sha256'].items():assert digest(Path(upstream)/file)==h,file
    from combustion_bench import mechanism_compare as mc
    alt,meta=creck_source(p,cache);mc.preflight(str(alt))
    design=pd.read_csv(ROOT/p['design']['path'],float_precision='round_trip');assert len(design)==160 and design.case_id.is_unique
    primary=[];rows=[]
    for mech,source in [('GRI30','gri30.yaml'),('CRECK159',str(alt))]:
        chosen=design if mech=='GRI30' else design[design.split=='mechanism_test']
        for gid,g in chosen.groupby('group_id',sort=False):
            s=g.iloc[0];pri,info,u,psr=mc.primary_for(source,s.h2_vol_pct,s.phi_primary,s.p_bar,return_stages=True)
            x=float(s.h2_vol_pct)/100;lhv,hhv=heating_values(ct,x)
            yf=float(u['CH4'].Y[0]+u['H2'].Y[0])
            # Common fuel-specific HHV reference for both mechanism comparisons;
            # actual fresh premix mass fraction recovered from the mechanism.
            a=info['primary_NO_mol_per_kg_primary']+info['primary_NO2_mol_per_kg_primary']
            primary.append(dict(mechanism=mech,group_id=gid,split=s.split,p_bar=s.p_bar,h2_vol_pct=s.h2_vol_pct,phi_primary=s.phi_primary,fuel_mass_fraction=yf,hhv_J_kg=hhv,primary_NOx_mol_per_kg_primary=a,**{k:v for k,v in info.items() if not k.startswith('primary_')}))
            for trajectory,t in g.groupby('trajectory',sort=False):
                t=t.sort_values('quench_ms');b=t.iloc[0]
                results=q.study_case(pri,b.air_mass_per_primary,b.specific_UA_W_per_kg_K,sample_ms=t.quench_ms.to_numpy(),n_per_interval=160)
                assert len(results)==len(t)
                for (_,v),z in zip(t.iterrows(),results):
                    assert abs(v.quench_ms-z['quench_ms'])<1e-10
                    no=z['exit_NO_mol_per_kg_primary'];no2=z['exit_NO2_mol_per_kg_primary']
                    assert no>=0 and no2>=0
                    normalized=nox_rate(no,no2,yf,hhv,energy_basis='HHV',reporting=REPORT)['nox_lb_mmbtu']
                    assert normalized>0
                    rows.append(dict(**{k:v[k] for k in ['split','group_id','trajectory','case_id']+KEYS},mechanism=mech,
                      exit_T_K=z['exit_T_K'],exit_NO_mol_per_kg_primary=no,exit_NO2_mol_per_kg_primary=no2,
                      primary_NOx_mol_per_kg_primary=a,fuel_mass_fraction=yf,hhv_J_kg=hhv,nox_lb_mmbtu_hhv=normalized,
                      **{k:z[k] for k in ['energy_residual_scaled','mass_residual','element_residual','pressure_residual','mix_element_residual','mix_enthalpy_residual_scaled','mix_species_residual']}))
            print('DIRECT',mech,gid,flush=True)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    d=pd.DataFrame(rows);pr=pd.DataFrame(primary)
    assert len(d)==176 and len(pr)==32 and not d.duplicated(['case_id','mechanism']).any()
    d.to_csv(out/'direct.csv',index=False);pr.to_csv(out/'direct_primaries.csv',index=False)
    (out/'mechanism_provenance.json').write_text(json.dumps(meta,indent=2)+'\n')
    (out/'conversion.log').write_bytes((Path(cache)/'conversion.log').read_bytes())
    print('Direct cases',len(d),'primary states',len(pr))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--upstream',required=True);a.add_argument('--cache',default='reference');a.add_argument('--output',default='results/v0.10-surrogate');z=a.parse_args();generate(z.upstream,z.cache,z.output)
