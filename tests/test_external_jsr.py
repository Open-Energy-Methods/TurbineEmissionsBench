import os
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import external_jsr as e
from physical_bridge import load_upstream,protocol as bridge_protocol

def test_frozen_rows_and_sources():
    p,d=e.protocol()
    assert d.groupby('series').size().to_dict()=={'CH4_16cc':5,'CH4_64cc':15,'H2_64cc':19}
    assert d.measured_o2_dry_pct.notna().sum()==24
    assert d.measured_nox_ppmvd.notna().sum()==5
    assert (d.pressure_Pa<5e5).all()
    assert p['qualification'].startswith('Only laboratory')

def test_report_basis():
    assert e.correct_dry(4.,15.)==4.
    assert e.correct_dry(10.,10.)==pytest.approx(10*5.9/10.9)
    for v,o in [(-1,15),(1,20.9),(1,float('nan'))]:
        with pytest.raises(ValueError):e.correct_dry(v,o)

def test_all_design_and_error_metrics():
    p,d=e.protocol()
    rows=[]
    for row in d.itertuples():
        for mech in p['mechanisms']:
            for name,offset,mult in e.DESIGN:
                rows.append(dict(case_id=row.case_id,series=row.series,mechanism=mech,scenario=name,predicted_nox_ppmvd15=row.measured_nox_ppmvd15+(0 if name=='nominal' else .5),predicted_o2_dry_pct=10.,predicted_nox_ppmvd=4.))
    nominal,summary=e.summarize(pd.DataFrame(rows),d,p)
    assert len(nominal)==78 and len(summary)==6
    assert (summary.mae_ppm==0).all() and (summary.descriptive_gate=='PASS').all()
    assert nominal.in_sensitivity_range.all()

@pytest.mark.parametrize('case_id',['A1-01','A4-01','A6-01','A6-19'])
def test_grithermochemical_closure(case_id):
    p,d=e.protocol();u=Path(os.environ.get('COMBUSTIONBENCH_PATH','upstream'))
    ct,q,m,r,n=load_upstream(u,bridge_protocol())
    row=next(x for x in d.itertuples(index=False) if x.case_id==case_id)
    v=e.solve(ct,m,q,'gri30.yaml',row,0,1,p)
    assert v['predicted_nox_ppmvd15']>=0.
    assert v['actual_residence_ms']==pytest.approx(row.residence_ms)
    assert v['species_balance_abs']<=p['gates']['species_balance_abs']
