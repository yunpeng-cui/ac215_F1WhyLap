"""Clean uploaded results/quali into a race-driver table; no model fitting."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd


def clean(source, out):
    source, out=Path(source),Path(out);out.mkdir(parents=True,exist_ok=True)
    keys=['Season','Round','DriverNumber']
    tables={name:pd.concat([pd.read_parquet(p) for p in sorted((source/name).glob('*.parquet'))],ignore_index=True) for name in ['results','quali']}
    r,q=tables['results'],tables['quali']
    for d in [r,q]:
        d['DriverNumber']=d.DriverNumber.astype('string').str.strip()
        assert not d.duplicated(keys).any(), 'Nonunique race/car keys'
    q=q[keys+['Abbreviation','DriverId','Position','Q1','Q2','Q3']].rename(columns={'Position':'QualiPosition','Abbreviation':'QualiDriver','DriverId':'QualiDriverId'})
    # Qualifying times have already been converted to seconds by the collector.
    for c in ['Q1','Q2','Q3']:
        q[c]=pd.to_numeric(q[c],errors='coerce').where(lambda s:np.isfinite(s)&(s>0))
    r=r.rename(columns={'Position':'FinishPosition','Abbreviation':'Driver','TeamName':'Team'})
    df=r.drop(columns=['Q1','Q2','Q3']).merge(q,on=keys,how='left',validate='one_to_one',indicator=True)
    named=df.QualiDriver.notna()&df.QualiDriver.ne('')
    mismatch=named & df.Driver.ne(df.QualiDriver)
    assert not mismatch.any(), 'Race/car join matched different drivers'
    excluded=df[df.FinishPosition.isna()|df.GridPosition.isna()].copy()
    excluded['ExclusionReason']='Missing finish or starting grid; no target imputation'
    df=df[df.FinishPosition.notna()&df.GridPosition.notna()].copy()
    df['GridPositionRaw']=df.GridPosition
    df['PitLaneStart']=df.GridPosition.eq(0).astype(int)
    field_size=df.groupby(['Season','Round']).Driver.transform('size')
    df.loc[df.PitLaneStart.eq(1),'GridPosition']=field_size[df.PitLaneStart.eq(1)]
    df['QualiPositionMissing']=df.QualiPosition.isna().astype(int)
    df['QualiPosition']=df.QualiPosition.fillna(df.GridPosition)
    df['Q1Missing']=df.Q1.isna().astype(int)
    fastest=df.groupby(['Season','Round']).Q1.transform('min')
    df['QualiGapPct']=100*(df.Q1/fastest-1)
    df['QualiDataUnavailable']=df.groupby(['Season','Round']).Q1.transform(lambda s:s.isna().all()).astype(int)
    df['UnusualRace']=((df.Season==2021)&(df.Round==12)).astype(int)
    keep=keys+['DriverId','Driver','TeamId','Team','GridPositionRaw','GridPosition','PitLaneStart','QualiPosition','QualiPositionMissing','Q1','Q2','Q3','Q1Missing','QualiGapPct','QualiDataUnavailable','FinishPosition','Status','Laps','Points','UnusualRace']
    df=df[keep].sort_values(keys).reset_index(drop=True)
    assert not df.duplicated(keys).any()
    assert df.FinishPosition.between(1,30).all()
    assert df.GridPosition.between(1,30).all()
    df.to_parquet(out/'prerace_v02_clean.parquet',index=False)
    excluded[keys+['DriverId','Driver','Status','ExclusionReason']].to_json(out/'excluded_entries.json',orient='records',indent=2)
    report={'source_results_rows':len(r),'source_quali_rows':len(q),'clean_rows':len(df),'races':len(df[['Season','Round']].drop_duplicates()),'excluded_entries':len(excluded),'pit_lane_starts':int(df.PitLaneStart.sum()),'qualifying_position_fallbacks':int(df.QualiPositionMissing.sum()),'missing_q1':int(df.Q1Missing.sum()),'races_without_q1':df.loc[df.QualiDataUnavailable.eq(1),['Season','Round']].drop_duplicates().to_dict('records'),'missing_raw_race':'2018_14 (per supplied metadata)','unusual_race_policy':'2021_12 retained and flagged for review; no lap-data-based exclusions applied','imputation_policy':'Qualifying rank falls back to grid with flag; missing times retained for training-only imputation. Q2/Q3 not imputed. Target never imputed.'}
    (out/'cleaning_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('out');a=p.parse_args();clean(a.source,a.out)
