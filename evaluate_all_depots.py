"""Evaluate saved demonstration models; no training. Run from project root."""
import argparse, hashlib, json, shutil
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
CAP=dict(zip(('Bexleyheath','Camden','Dartford','Islington','Mount Pleasant','Orpington','Premier Park','Victoria','Whitechapel'),(17,21,45,13,260,14,70,29,55)))
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def save(p,d):
    p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix('.tmp'); t.write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf-8'); t.replace(p)
def data(depot):
    f=pd.read_csv(ROOT/f"UKPN_OptimisePrime_{depot.replace(' ','_')}.csv",parse_dates=['timestamp']).set_index('timestamp').sort_index()
    if f.index.has_duplicates: raise ValueError('Duplicate timestamps')
    s=pd.to_numeric(f.demand_kw,errors='coerce').resample('15min').mean(); valid=s.notna() & np.isfinite(s) & s.ge(0)
    days=valid.resample('D').sum(); dates=days[days==96].index; groups=dates.to_series().diff().dt.days.ne(1).cumsum(); block=max((g.index for _,g in dates.to_series().groupby(groups)),key=len)
    idx=pd.date_range(block[0],periods=len(block)*96,freq='15min'); flags=f.observed.astype(str).str.lower().isin(['1','true','yes']).resample('15min').min().reindex(idx,fill_value=False).fillna(False)
    return s.reindex(idx).to_numpy().reshape(-1,96),flags.to_numpy(dtype=bool).reshape(-1,96),block

def metrics(a,p,mask,cap):
    if not np.isfinite(p).all(): raise ValueError('Nonfinite predictions')
    x,y=a[mask],p[mask]; e=y-x
    if not len(x): raise ValueError('No observed targets')
    tp=int(((x>=cap)&(y>=cap)).sum()); fp=int(((x<cap)&(y>=cap)).sum()); fn=int(((x>=cap)&(y<cap)).sum()); tn=int(((x<cap)&(y<cap)).sum()); div=lambda n,d: float(n/d) if d else None
    rec=div(tp,tp+fn); spec=div(tn,tn+fp); m=x>.1; full=mask.all(axis=1)
    return dict(test_mae_kw=float(abs(e).mean()),test_rmse_kw=float(np.sqrt((e**2).mean())),test_r2=1-div((e**2).sum(),((x-x.mean())**2).sum()) if np.var(x)>0 else None,test_mape_pct=float(100*np.mean(abs(e[m]/x[m]))) if m.any() else None,test_peak_error_kw=float(np.mean(abs(a[full].max(axis=1)-p[full].max(axis=1)))) if full.any() else None,peak_complete_windows=int(full.sum()),test_f1_score=div(2*tp,2*tp+fp+fn),test_balanced_accuracy=(rec+spec)/2 if rec is not None and spec is not None else None,test_breach_recall=rec,test_false_alarm_ratio=div(fp,tp+fp),risk_capacity_kw=cap,risk_tp=tp,risk_fp=fp,risk_fn=fn,risk_tn=tn,risk_evaluated_points=len(x))

def evaluate(depot,kind,days,flags,dates):
    import tensorflow as tf
    slug=depot.lower().replace(' ','_'); models=ROOT/'models'; cut=int(len(days)*.85); horizon=3 if kind=='short' else 30; look=1 if kind=='short' else 60
    origins=np.arange(max(cut,look),len(days)-horizon+1,horizon if kind=='short' else 1)
    if not len(origins): raise ValueError('No full test windows')
    a=np.stack([days[o:o+horizon].reshape(-1) for o in origins]); mask=np.stack([flags[o:o+horizon].reshape(-1) for o in origins]); x=np.stack([days[o-look:o] for o in origins]).astype('float32')
    if kind=='short':
        path=models/f'{slug}.keras'; scaler=models/f'{slug}_scalers.npz'; out=models/'short_term_lstm_evaluation'/f'{slug}.json'; meta={}
        with np.load(scaler) as z: xm,xs,ym,ys=[float(z[k].reshape(-1)[0]) for k in ('x_mean','x_scale','y_mean','y_scale')]
        if min(xs,ys)<=0: raise ValueError('Invalid scaler')
        model=tf.keras.models.load_model(path,compile=False); w=x.reshape(-1,96); p=np.empty_like(a)
        @tf.function(input_signature=[tf.TensorSpec((None,96,1),tf.float32)])
        def step(v): return model(v,training=False)
        for i in range(288):
            v=np.maximum(0,step(((w-xm)/xs).astype('float32')[...,None]).numpy().reshape(-1)*ys+ym); p[:,i]=v; w=np.concatenate([w[:,1:],v[:,None]],axis=1)
        identity={'model_sha256':digest(path),'scaler_sha256':digest(scaler)}
    else:
        path=models/'long_term_lstm'/slug/'model.keras'; out=path.parent/'metadata.json'; meta=read(out); model=tf.keras.models.load_model(path,compile=False); mean,std=float(meta['mean']),float(meta['std']); p=np.maximum(0,model.predict((x-mean)/std,verbose=0).reshape(a.shape)*std+mean); identity={'model_sha256':digest(path),'normalization':[mean,std]}
        meta.pop('test_baseline_mae_kw',None)
    r=metrics(a,p,mask,CAP[depot]); r.update(identity,depot=depot,test_windows=len(origins),test_points=int(mask.sum()),test_start=str(dates[origins[0]]),test_last_target=str(dates[origins[-1]+horizon-1]),evaluation_scope='Observed targets only; full forecast targets after 85% cutoff; raw saved model, not future-date hybrid; original training provenance not independently verified',peak_error_definition='Mean absolute peak error over fully observed forecast windows',mape_min_actual_kw=.1)
    meta.update(r); save(out,meta); tf.keras.backend.clear_session(); print(depot,kind,json.dumps(r),flush=True); return dict(r,evaluation_mae_kw=r['test_mae_kw'])

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--depot',choices=['all',*CAP],default='all'); args=ap.parse_args(); combined=ROOT/'lstm_capacity_evaluations.json'; backup=ROOT/'evaluation_backups'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); backup.mkdir(parents=True)
    paths=[combined,*ROOT.glob('models/short_term_lstm_evaluation/*.json'),*ROOT.glob('models/long_term_lstm/*/metadata.json')]
    for p in paths:
        if p.exists(): q=backup/p.relative_to(ROOT); q.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,q)
    records=read(combined) if combined.exists() else {}; failures=[]
    for depot in CAP if args.depot=='all' else [args.depot]:
        try: d,f,t=data(depot)
        except Exception as e: failures.append(f'{depot}: {e}'); continue
        for kind in ('short','long'):
            try: records.setdefault(depot,{})[kind]=evaluate(depot,kind,d,f,t); save(combined,records)
            except Exception as e: failures.append(f'{depot} {kind}: {e}'); print(failures[-1],flush=True)
    print('Backups:',backup); print('Failures:',failures); raise SystemExit(bool(failures))
if __name__=='__main__': main()
