"""Reproducible pre-race feature engineering, evaluation and dashboard export.
Run: python train_models.py --input ../prerace_v02_clean.parquet --out .
"""
import argparse,json,platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn,joblib,scipy
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression,LogisticRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score,brier_score_loss,roc_auc_score
BASE=['GridPosition','QualiPosition','DriverForm3']
FEATURES=BASE+['QualiGapPct','DriverPodiumRate3','TeamForm3','PitLaneStart','PriorRaceCount','QualiPositionMissing','Q1Missing']
KEY=['Season','Round','DriverId']


def engineer(raw):
    """Rebuild histories at race start; reset each season; never use current outcomes."""
    df=raw.sort_values(KEY).reset_index(drop=True).copy()
    assert not df.duplicated(KEY).any()
    df['DriverForm3']=np.nan;df['DriverPodiumRate3']=np.nan;df['TeamForm3']=np.nan;df['PriorRaceCount']=0
    dh,th={},{}
    for (season,rnd),race in df.groupby(['Season','Round'],sort=True):
        for i,row in race.iterrows():
            history=dh.get((season,row.DriverId),[])[-3:]
            team=th.get((season,row.TeamId),[])[-3:]
            df.loc[i,'PriorRaceCount']=len(history)
            df.loc[i,'DriverForm3']=np.mean(history) if history else row.GridPosition
            df.loc[i,'DriverPodiumRate3']=np.mean(np.array(history)<=3) if history else 0.0
            df.loc[i,'TeamForm3']=np.mean(team) if team else np.nan
        for row in race.itertuples(): dh.setdefault((season,row.DriverId),[]).append(row.FinishPosition)
        for team,mean in race.groupby('TeamId').FinishPosition.mean().items(): th.setdefault((season,team),[]).append(mean)
    df['Split']=np.where(df.Season<=2022,'train',np.where(df.Season==2023,'validation','test'))
    return df


def labels(df): return np.where(df.FinishPosition==1,0,np.where(df.FinishPosition<=3,1,2))

def calibration(y,p):
    rows=[]
    bins=np.minimum((p*10).astype(int),9)
    for b in range(10):
        use=bins==b
        if use.any(): rows.append({'bin':b,'count':int(use.sum()),'predicted':float(np.mean(p[use])),'observed':float(np.mean(y[use]))})
    return rows


def evaluate(df,pos,win,podium):
    x=df.copy();x['pred']=pos;x['win']=win;x['pod']=podium
    wp=[];overlap=[];exact=[]
    for _,race in x.groupby(['Season','Round']):
        pick=race.loc[race.win.idxmax()]
        wp.append(pick.FinishPosition==1)
        top=race.nlargest(3,'pod',keep='first')
        actual=set(race.loc[race.FinishPosition<=3,'DriverId'])
        chosen=set(top.DriverId)
        overlap.append(len(actual&chosen)/3);exact.append(actual==chosen)
    ywin=(x.FinishPosition==1).to_numpy();ypod=(x.FinishPosition<=3).to_numpy()
    return {'rows':len(x),'races':len(wp),'mae':float(mean_absolute_error(x.FinishPosition,pos)),
        'rmse':float(np.sqrt(mean_squared_error(x.FinishPosition,pos))),'r2':float(r2_score(x.FinishPosition,pos)),
        'winner_pick_accuracy':float(np.mean(wp)),'podium_overlap':float(np.mean(overlap)),'podium_exact':float(np.mean(exact)),
        'win_brier':float(brier_score_loss(ywin,win)),'podium_brier':float(brier_score_loss(ypod,podium)),
        'win_auc':float(roc_auc_score(ywin,win)),'podium_auc':float(roc_auc_score(ypod,podium)),
        'calibration':{'win':calibration(ywin,win),'podium':calibration(ypod,podium)}}


def run(source,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    raw=pd.read_parquet(source)
    df=engineer(raw);train=df[df.Split=='train']
    assert (train.Season<=2022).all() and not train.empty
    artifacts={};predictions={}
    for name,features in [('original',BASE),('expanded',FEATURES)]:
        position=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LinearRegression()).fit(train[features],train.FinishPosition)
        events=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(max_iter=3000,C=1.0)).fit(train[features],labels(train))
        assert list(events.classes_)==[0,1,2]
        p=events.predict_proba(df[features]);pos=position.predict(df[features])
        predictions[name]=(pos,p[:,0],p[:,:2].sum(axis=1))
        artifacts[name]={'position':position,'events':events,'features':features}
        for suffix,values in zip(['Position','WinProbability','PodiumProbability'],predictions[name]): df[name+'_'+suffix]=values
    grid=(df.GridPosition.to_numpy(),(df.GridPosition==1).astype(float).to_numpy(),(df.GridPosition<=3).astype(float).to_numpy())
    # Training-only rates with a Beta(1,1) prior for each grid position.
    rates=train.groupby('GridPosition').agg(n=('DriverId','size'),finish=('FinishPosition','mean'),wins=('FinishPosition',lambda s:(s==1).sum()),podiums=('FinishPosition',lambda s:(s<=3).sum()))
    rates['win']=(rates.wins+1)/(rates.n+2);rates['podium']=(rates.podiums+1)/(rates.n+2)
    ratepos=df.GridPosition.map(rates.finish).fillna(train.FinishPosition.mean()).to_numpy()
    ratewin=df.GridPosition.map(rates.win).fillna(((train.FinishPosition==1).sum()+1)/(len(train)+2)).to_numpy()
    ratepod=df.GridPosition.map(rates.podium).fillna(((train.FinishPosition<=3).sum()+1)/(len(train)+2)).to_numpy()
    predictions['grid']=grid;predictions['historical_grid']=(ratepos,ratewin,ratepod)
    report={'features':FEATURES,'baseline_features':BASE,'protocol':'Fit only 2018–2022. Validate on 2023. Frozen estimators tested on 2024–2025. Histories update from earlier completed races and reset each season. No test-based model selection.',
        'runtime':{'python':platform.python_version(),'sklearn':sklearn.__version__,'pandas':pd.__version__,'numpy':np.__version__,'scipy':scipy.__version__,'joblib':joblib.__version__},'split_counts':{},'metrics':{},'per_season':{},'checks':{}}
    for split in ['train','validation','test']:
        mask=(df.Split==split).to_numpy();report['split_counts'][split]={'rows':int(mask.sum()),'races':int(df.loc[mask,['Season','Round']].drop_duplicates().shape[0])}
        report['metrics'][split]={name:evaluate(df[mask],*[a[mask] for a in values]) for name,values in predictions.items()}
    for season in [2023,2024,2025]:
        mask=(df.Season==season).to_numpy();report['per_season'][str(season)]={name:evaluate(df[mask],*[a[mask] for a in v]) for name,v in predictions.items()}
    # Checks: outcome edits must not affect the same or earlier race's features.
    changed=raw.copy();changed.loc[(changed.Season==2024)&(changed.Round>=5),'FinishPosition']=20
    alternate=engineer(changed);mask=(df.Season<2024)|((df.Season==2024)&(df.Round<=5))
    np.testing.assert_allclose(df.loc[mask,FEATURES],alternate.loc[mask,FEATURES],equal_nan=True)
    first=df.groupby(['Season','DriverId']).head(1)
    assert (first.PriorRaceCount==0).all()
    assert not df.duplicated(KEY).any()
    for name in ['original','expanded']:
        assert df[name+'_WinProbability'].between(0,1).all()
        assert (df[name+'_WinProbability']<=df[name+'_PodiumProbability']+1e-12).all()
        assert df[name+'_PodiumProbability'].between(0,1).all()
    # All imputation medians must match training-only medians.
    np.testing.assert_allclose(artifacts['expanded']['events'][0].statistics_,train[FEATURES].median().to_numpy())
    report['checks']={'past_only_history':True,'season_resets':True,'unique_keys':True,'probability_bounds_and_order':True,'training_only_imputation':True}
    report['correlations']=train[FEATURES].corr().round(3).fillna(0).to_dict()
    df.to_parquet(out/'features_and_predictions.parquet',index=False);df.to_csv(out/'features_and_predictions.csv',index=False)
    joblib.dump(artifacts,out/'models.joblib');rates.to_csv(out/'historical_grid_rates.csv')
    (out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    # Dashboard keeps outcomes for explicit historical evaluation; no live claims.
    columns=KEY+['Driver','Team','GridPosition','QualiPosition','FinishPosition','Split']+FEATURES[2:]+[n+'_'+s for n in ['original','expanded'] for s in ['Position','WinProbability','PodiumProbability']]
    records=json.loads(df[list(dict.fromkeys(columns))].to_json(orient='records'))
    payload={'report':report,'drivers':records}
    (out/'dashboard-data.js').write_text('window.MODEL_DATA='+json.dumps(payload,separators=(',',':'))+';\n')
    print(json.dumps({'splits':report['split_counts'],'test':{n:{k:v for k,v in m.items() if k!='calibration'} for n,m in report['metrics']['test'].items()},'checks':report['checks']},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--out',required=True);a=p.parse_args();run(a.input,a.out)
