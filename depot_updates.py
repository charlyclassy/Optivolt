"""Optivolt depot updates and version management.

No TensorFlow import, model loading or retraining occurs when opening the page.
Model versions are tenant-scoped and activated only by an explicit user action.
"""
from __future__ import annotations
import hashlib
import html
import io
import json
import os
import re
import shutil
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
BUILTIN = {
    'Bexleyheath':17., 'Dartford':45., 'Islington':13., 'Mount Pleasant':260.,
    'Orpington':14., 'Premier Park':70., 'Whitechapel':55., 'Camden':21., 'Victoria':29.
}

def _scope():
    user = st.session_state.get('user') or {}
    raw = str(user.get('org_id') or 'unassigned')
    return re.sub(r'[^A-Za-z0-9_-]', '_', raw)[:80]

def _store():
    return Path(os.getenv('OPTIVOLT_STATE_DIR', '.app_state')).resolve() / 'organisations' / _scope() / 'depot_versions'

def _slug(name):
    return hashlib.sha256(name.casefold().strip().encode()).hexdigest()[:20]

def depot_dir(name):
    return _store() / _slug(name)

def registry_path():
    return _store() / 'registry.json'

def registry():
    p=registry_path()
    if not p.exists(): return {}
    try:
        d=json.loads(p.read_text())
        return d if isinstance(d,dict) else {}
    except (OSError,ValueError): return {}

def visible_depots():
    """Depots visible to the current organisation, including bundled UKPN depots."""
    records = registry()
    # Bundled research depots are explicitly opt-in demo data. Organisation
    # uploads remain tenant-scoped through registry() / _scope().
    demo = bool(st.session_state.get('optivolt_demo_mode', False))
    candidates = [*BUILTIN, *records] if demo else list(records)
    return [n for n in dict.fromkeys(candidates)
            if not records.get(n, {}).get('removed', False)]


def remove_depot(name):
    """Reversibly remove a depot from this organisation's workspace.

    Bundled UKPN source data and model files are never deleted. Uploaded data
    and model versions remain stored for restoration.
    """
    if name not in set(BUILTIN) | set(registry()):
        raise ValueError('Depot does not exist.')
    records = registry()
    rec = records.get(name, {})
    records[name] = {**rec, 'removed': True, 'removed_at': _utc()}
    _save_registry(records)


def restore_depot(name):
    records = registry()
    if name not in records or not records[name].get('removed'):
        raise ValueError('Depot is not archived.')
    records[name] = {**records[name], 'removed': False}
    _save_registry(records)


def render_depot_management():
    """Explicit, reversible depot removal with confirmation."""
    with st.expander('Manage depots · Remove or restore', expanded=False):
        st.caption('Remove hides a depot from this organisation’s workspace. '
                   'Its data and model versions are retained so it can be restored. '
                   'Bundled UKPN source files are never deleted.')
        names = visible_depots()
        if names:
            name = st.selectbox('Depot to remove', names, key='manage_remove_depot')
            st.caption('Original UKPN depot' if name in BUILTIN else 'Uploaded depot')
            confirmed = st.checkbox(f'Confirm removal of {name}', key=f'remove_confirm_{_slug(name)}')
            if st.button('Remove depot from workspace', disabled=not confirmed, key='remove_depot_action'):
                remove_depot(name)
                st.success(f'{name} removed from this workspace. You can restore it below.')
                st.rerun()
        else:
            st.info('No active depots in this workspace.')
        archived = [n for n, rec in registry().items() if rec.get('removed')]
        if archived:
            name = st.selectbox('Restore a removed depot', archived, key='manage_restore_depot')
            if st.button('Restore depot', key='restore_depot_action'):
                restore_depot(name)
                st.success(f'{name} restored.')
                st.rerun()


def _save_registry(d):
    path=registry_path();path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(d,indent=2),encoding='utf8')
    temp.replace(path)

def configured_thresholds(name):
    """One organisation-scoped source for operational capacity and warning."""
    info = registry().get(name, {})
    path = depot_dir(name) / 'planning_thresholds.json'
    try:
        saved = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        saved = {}
    # Existing registry values remain valid for uploaded depots.
    override = st.session_state.get('depot_threshold_overrides', {}).get(name, {})
    record = {**info, **override, **saved}
    cap = float(record.get('capacity_kw', BUILTIN.get(name, 17.)))
    warn = float(record.get('warning_kw', round(cap * .8, 1)))
    if not np.isfinite(cap) or cap <= 0 or not np.isfinite(warn) or not 0 <= warn <= cap:
        raise ValueError(f'Invalid configured thresholds for {name}. Review Depot Setup.')
    return cap, warn


def save_configured_thresholds(name, capacity, warning):
    capacity, warning = float(capacity), float(warning)
    if not np.isfinite(capacity) or not np.isfinite(warning) or capacity <= 0 or not 0 <= warning <= capacity:
        raise ValueError('Warning must be between zero and the positive grid capacity.')
    path = depot_dir(name) / 'planning_thresholds.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps({'capacity_kw': capacity, 'warning_kw': warning}), encoding='utf-8')
    temp.replace(path)


def _builtin_file(name):
    return ROOT / f"UKPN_OptimisePrime_{name.replace(' ','_')}.csv"

def original_artifacts(name):
    slug=name.lower().replace(' ','_').replace('-','_')
    return ROOT/'models'/f'{slug}.keras',ROOT/'models'/f'{slug}_scalers.npz'

def active_paths(name):
    rec=registry().get(name,{})
    v=rec.get('active','original')
    if v!='original':
        folder=depot_dir(name)/'versions'/v
        m,s=folder/'model.keras',folder/'scalers.npz'
        if m.is_file() and s.is_file(): return m,s
        return m,s  # Never silently substitute another version.
    if name not in BUILTIN:
        return depot_dir(name)/'not_activated'/'model.keras', depot_dir(name)/'not_activated'/'scalers.npz'
    return original_artifacts(name)

def data_path(name):
    file=depot_dir(name)/'observations.csv'
    if file.is_file(): return file
    if name in BUILTIN: return _builtin_file(name)
    return None

def dataset_revision(name):
    p=data_path(name)
    return (str(p),p.stat().st_mtime_ns,p.stat().st_size) if p and p.exists() else ('',0,0)

def model_revision(name):
    m,s=active_paths(name)
    return (str(m),m.stat().st_mtime_ns if m.exists() else 0,str(s),s.stat().st_mtime_ns if s.exists() else 0)

@st.cache_data(show_spinner=False,max_entries=24)
def _read_csv(path,mtime,size):
    return pd.read_csv(path)

def observations(name):
    path=data_path(name)
    if path is None or not path.exists():
        raise FileNotFoundError(f'No saved observations available for {name}')
    frame=_read_csv(str(path),path.stat().st_mtime_ns,path.stat().st_size)
    return _normalise(frame)

def _normalise(df):
    df=df.copy(); df.columns=[str(c).strip() for c in df.columns]
    t=next((c for c in df if c.lower() in ('timestamp','datetime','date_time','time','date')),None)
    k=next((c for c in df if c.lower() in ('demand_kw','demand (kw)','demand','load_kw','power_kw','demandkw')),None)
    if t is None: t=next((c for c in df if 'time' in c.lower() or 'date' in c.lower()),None)
    if k is None: k=next((c for c in df if 'demand' in c.lower() or 'load' in c.lower() or 'kw' in c.lower()),None)
    if t is None or k is None: raise ValueError('Upload needs a timestamp/date column and demand (kW) column.')
    out=pd.DataFrame({'timestamp':pd.to_datetime(df[t],errors='coerce',utc=True).dt.tz_localize(None),
                      'demand_kw':pd.to_numeric(df[k],errors='coerce')}).dropna()
    out=out[(out.demand_kw>=0)&np.isfinite(out.demand_kw)]
    out=out.drop_duplicates('timestamp',keep='last').sort_values('timestamp')
    if out.empty: raise ValueError('No valid timestamps and nonnegative demand values found.')
    return out.reset_index(drop=True)

def preprocessing_audit(raw):
    """Report cleaning decisions on the raw uploaded file before normalization."""
    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]
    t = next((c for c in df if c.lower() in ('timestamp','datetime','date_time','time','date')), None)
    k = next((c for c in df if c.lower() in ('demand_kw','demand (kw)','demand','load_kw','power_kw','demandkw')), None)
    if t is None: t = next((c for c in df if 'time' in c.lower() or 'date' in c.lower()), None)
    if k is None: k = next((c for c in df if 'demand' in c.lower() or 'load' in c.lower() or 'kw' in c.lower()), None)
    if t is None or k is None:
        raise ValueError('Upload needs a timestamp/date column and demand (kW) column.')
    times = pd.to_datetime(df[t], errors='coerce', utc=True).dt.tz_localize(None)
    demand = pd.to_numeric(df[k], errors='coerce')
    invalid_time = times.isna()
    invalid_demand = demand.isna() | ~np.isfinite(demand)
    negative = demand.lt(0) & ~invalid_demand
    eligible = ~(invalid_time | invalid_demand | negative)
    valid_times = times[eligible]
    duplicates = int(valid_times.duplicated(keep='last').sum())
    cleaned = _normalise(df)
    slot_counts = cleaned.timestamp.dt.floor('15min').value_counts()
    collided_slots = int((slot_counts - 1).clip(lower=0).sum())
    regular = _regular(cleaned)
    step = pd.Timedelta(minutes=15)
    gaps = regular.index.to_series().diff().dropna()
    missing_slots = int(sum(max(0, int(delta / step) - 1) for delta in gaps if delta > step))
    off_grid = int((cleaned.timestamp != cleaned.timestamp.dt.floor('15min')).sum())
    # Describe the operations actually performed on the audit's model series.
    time_n = int(invalid_time.sum())
    demand_n = int(invalid_demand.sum())
    negative_n = int(negative.sum())
    return [
        {'Step':'1. Read uploaded file','Result':f'{len(df):,} raw rows','Action Performed':f'Loaded {len(df):,} readings and identified timestamp and demand columns.'},
        {'Step':'2. Validate timestamps','Result':f'{time_n:,} invalid','Action Performed':f'Identified and excluded {time_n:,} readings with invalid or missing timestamps.' if time_n else 'Validated all timestamps; none were invalid or missing.'},
        {'Step':'3. Validate demand values','Result':f'{demand_n:,} invalid','Action Performed':f'Identified and excluded {demand_n:,} readings with missing, nonnumeric or infinite demand.' if demand_n else 'Validated all demand values; none were missing, nonnumeric or infinite.'},
        {'Step':'4. Validate demand range','Result':f'{negative_n:,} negative','Action Performed':f'Identified and excluded {negative_n:,} negative demand readings.' if negative_n else 'No negative demand readings were detected.'},
        {'Step':'5. Resolve duplicate timestamps','Result':f'{duplicates:,} duplicates','Action Performed':f'Removed {duplicates:,} duplicate readings; retained the last valid reading per timestamp.' if duplicates else 'No duplicate timestamps were detected among valid readings.'},
        {'Step':'6. Sort observations','Result':f'{len(cleaned):,} cleaned rows','Action Performed':f'Sorted {len(cleaned):,} cleaned readings chronologically.'},
        {'Step':'7. Align 15-minute slots','Result':f'{off_grid:,} off-grid; {collided_slots:,} slot overlaps','Action Performed':('In the audit model series: ' + (f'Aligned {off_grid:,} off-grid timestamps to 15-minute boundaries. ' if off_grid else 'All timestamps were already aligned. ') + (f'Consolidated {collided_slots:,} excess same-slot readings by averaging.' if collided_slots else 'No slot overlaps were detected.'))},
        {'Step':'8. Check continuity','Result':f'{missing_slots:,} missing 15-minute slots','Action Performed':f'Identified {missing_slots:,} missing intervals and preserved gaps without interpolation.' if missing_slots else 'Checked continuity; no missing 15-minute intervals were detected.'},
        {'Step':'9. Prepare model series','Result':f'{len(regular):,} usable time slots','Action Performed':f'Prepared {len(regular):,} usable time slots in the audit model series. Splitting and scaling are separate model-training steps.'},
    ]


def read_upload_raw(blob, filename):
    if filename.lower().endswith('.csv'): return pd.read_csv(io.BytesIO(blob))
    if filename.lower().endswith('.xlsx'): return pd.read_excel(io.BytesIO(blob))
    raise ValueError('Upload CSV or XLSX only.')


@st.cache_data(show_spinner=False,max_entries=12)
def parse_upload(blob,filename):
    return _normalise(read_upload_raw(blob, filename))

def _utc():return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')

def merge_data(name,new,mode='Append new timestamps'):
    if mode=='Replace dataset': return new.copy(),len(new),0
    try: old=observations(name)
    except FileNotFoundError: old=pd.DataFrame(columns=['timestamp','demand_kw'])
    if old.empty: return new.copy(),len(new),0
    new_only=new[~new.timestamp.isin(old.timestamp)]
    merged=pd.concat([old,new_only],ignore_index=True).sort_values('timestamp').reset_index(drop=True)
    return merged,len(new_only),len(new)-len(new_only)

def save_data(name,merged,capacity):
    folder=depot_dir(name);folder.mkdir(parents=True,exist_ok=True)
    p=folder/'observations.csv';tmp=folder/'observations.tmp'
    merged.to_csv(tmp,index=False);tmp.replace(p)
    reg=registry();prev=reg.get(name,{})
    reg[name]={**prev,'capacity_kw':float(capacity),'active':prev.get('active','original'),
               'last_data_update':_utc(),'rows':len(merged)}
    _save_registry(reg)
    _read_csv.clear()

def _load_model(name, version='active'):
    import tensorflow as tf
    if version=='original': paths=original_artifacts(name)
    elif version=='active': paths=active_paths(name)
    else:
        folder=depot_dir(name)/'versions'/version
        paths=(folder/'model.keras',folder/'scalers.npz')
    m,s=paths
    if not m.is_file() or not s.is_file(): raise FileNotFoundError(f'Model artifacts unavailable for {name}: {m.name}, {s.name}')
    model=tf.keras.models.load_model(str(m),compile=False)
    with np.load(s) as f:
        xm,xs,ym,ys=(float(np.asarray(f[k]).ravel()[0]) for k in ('x_mean','x_scale','y_mean','y_scale'))
    return model,(xm,max(xs,1e-12),ym,max(ys,1e-12))

def _windows(series,start=96):
    from numpy.lib.stride_tricks import sliding_window_view
    y=series.to_numpy(np.float32)
    if len(y)<=start:raise ValueError('At least 97 15-minute records are required.')
    windows=sliding_window_view(y,97)[:,:96].copy()
    # Compare timedeltas, not raw datetime integers: pandas can use ns, us or ms.
    # A 24-hour endpoint difference alone is not enough: check every 15-min step.
    index = pd.DatetimeIndex(series.index)
    steps_ok = (index[1:] - index[:-1]) == pd.Timedelta(minutes=15)
    consecutive = np.concatenate(([0], np.cumsum(~np.asarray(steps_ok, dtype=bool))))
    valid = (consecutive[96:] == consecutive[:-96])
    if not np.any(valid):
        longest = 1
        run = 1
        for good in steps_ok:
            run = run + 1 if good else 1
            longest = max(longest, run)
        raise ValueError(
            f'No 97-reading continuous window found. Longest consecutive run: {longest} readings '
            f'(required: 97). Check timestamp spacing and duplicates.'
        )
    return windows[valid],y[96:][valid],np.arange(96,len(y))[valid]

def _regular(df):
    # Group by 15-minute slots without filling months/years between uploads.
    aligned=df.assign(timestamp=df.timestamp.dt.floor('15min'))
    return aligned.groupby('timestamp').demand_kw.mean().sort_index().dropna()

def _predict(model,scalers,X):
    xm,xs,ym,ys=scalers
    scaled=((X-xm)/xs).astype(np.float32)[...,None]
    pred=model.predict(scaled,verbose=0,batch_size=512).reshape(-1)*ys+ym
    return np.maximum(pred,0.)

def _scores(actual,pred,capacity):
    err=actual-pred;breach=actual>=capacity;alert=pred>=capacity
    tp=int(np.sum(breach&alert));fn=int(np.sum(breach&~alert));fp=int(np.sum(~breach&alert))
    tn=int(np.sum(~breach&~alert))
    return {'MAE (kW)':round(float(np.mean(np.abs(err))),3),'RMSE (kW)':round(float(np.sqrt(np.mean(err**2))),3),
            'R²':round(float(1-np.sum(err**2)/np.sum((actual-actual.mean())**2)),3) if np.var(actual)>0 else None,
            'Breach recall (%)':round(100*tp/(tp+fn),1) if tp+fn else None,
            'False alarm ratio (%)':round(100*fp/(tp+fp),1) if tp+fp else None,
            'Breach precision (%)':round(100*tp/(tp+fp),1) if tp+fp else None,
            'F1-score':round(2*tp/(2*tp+fp+fn),3) if 2*tp+fp+fn else None,
            'Balanced accuracy (%)':round(50*((tp/(tp+fn))+(tn/(tn+fp))),1) if tp+fn and tn+fp else None,
            'Specificity (%)':round(100*tn/(tn+fp),1) if tn+fp else None,
            'Mean bias error (kW)':round(float(np.mean(pred-actual)),3),
            'Observations':int(len(actual))}

def evaluate(name,new,capacity,version='active'):
    # Upload must be later than saved historical data to support genuinely new-data scoring.
    series=_regular(new)
    X,y,_=_windows(series)
    model,scalers=_load_model(name,version)
    scores=_scores(y,_predict(model,scalers,X),capacity)
    del model
    return scores

MIN_TRAINING_OBSERVATIONS = 1000
EVALUATION_METRICS = (
    'MAE (kW)', 'RMSE (kW)', 'R²', 'Breach recall (%)',
    'False alarm ratio (%)', 'Breach precision (%)', 'F1-score',
    'Balanced accuracy (%)', 'Specificity (%)', 'Mean bias error (kW)',
)


def _selected_metric_columns():
    selected = st.multiselect(
        'Evaluation metrics to display', EVALUATION_METRICS,
        default=list(EVALUATION_METRICS[:5]), key='optivolt_selected_evaluation_metrics',
        help='The original five metrics are selected by default. Choose any of the ten.'
    )
    return selected or list(EVALUATION_METRICS[:5])


def _uploaded_model_decision(model_scores, baseline_scores):
    """Conservative recommendation based on a matched previous-day baseline."""
    if not baseline_scores or model_scores.get('Observations', 0) < 96:
        return ('Further validation required',
                'Insufficient comparable observations or baseline evidence. Do not approve this model yet.')
    mae = model_scores.get('MAE (kW)')
    base_mae = baseline_scores.get('MAE (kW)')
    if mae is None or base_mae is None:
        return 'Further validation required', 'MAE comparison is unavailable.'
    recall = model_scores.get('Breach recall (%)')
    if mae >= base_mae:
        return ('Retraining recommended',
                f'Model MAE ({mae:.3f} kW) does not beat the previous-day baseline ({base_mae:.3f} kW). '
                'Review data quality and train a depot-specific model.')
    if recall is not None and recall < 80:
        return ('Retraining / further validation recommended',
                f'Model beats the baseline on MAE ({mae:.3f} vs {base_mae:.3f} kW), '
                f'but breach recall is only {recall:.1f}%. Review missed peaks before using it for planning.')
    if recall is None:
        return ('Promising — breach detection not assessed',
                f'Model MAE ({mae:.3f} kW) beats baseline ({base_mae:.3f} kW), '
                'but no actual breaches were available to measure recall. Test on representative peaks.')
    return ('Promising — human review required',
            f'Model beats previous-day baseline on MAE ({mae:.3f} vs {base_mae:.3f} kW) '
            f'and breach recall is {recall:.1f}%. Review false alarms and multi-day forecasts before activation.')


def _evaluate_with_baseline(name, incoming, capacity):
    """Evaluate saved model and previous-day baseline on identical eligible targets."""
    series = _regular(incoming)
    X, y, positions = _windows(series)
    model, scalers = _load_model(name)
    prediction = _predict(model, scalers, X)
    del model
    model_scores = _scores(y, prediction, capacity)
    # A previous-day baseline needs a reading exactly 96 15-minute slots earlier.
    timestamps = series.index
    prior = timestamps[positions] - pd.Timedelta(days=1)
    prior_values = series.reindex(prior).to_numpy(dtype=float)
    valid = np.isfinite(prior_values)
    baseline_scores = _scores(y[valid], prior_values[valid], capacity) if valid.any() else None
    # Compare model on exactly the baseline-eligible observations, not different samples.
    matched_scores = _scores(y[valid], prediction[valid], capacity) if valid.any() else None
    return model_scores, baseline_scores, matched_scores



def training_readiness(df, minimum_training_rows=MIN_TRAINING_OBSERVATIONS):
    """Count eligible training targets, not merely uploaded CSV rows."""
    series = _regular(df)
    n = len(series)
    cut = int(n * .70)
    val_end = int(n * .85)
    try:
        _, _, target_positions = _windows(series)
        train_count = int(np.count_nonzero(target_positions < cut))
        validation_count = int(np.count_nonzero((target_positions >= cut) & (target_positions < val_end)))
        test_count = int(np.count_nonzero(target_positions >= val_end))
        detail = None
    except ValueError as exc:
        train_count = validation_count = test_count = 0
        detail = str(exc)
    ready = train_count >= minimum_training_rows and validation_count >= 96 and test_count >= 96
    return {'valid_rows': n, 'train_rows': train_count, 'validation_rows': validation_count,
            'test_rows': test_count, 'ready': ready, 'detail': detail}


def train_candidate(name,merged,capacity,epochs,progress,batch_size=128,learning_rate=0.001,patience=4,status=None,minimum_training_rows=MIN_TRAINING_OBSERVATIONS):
    import tensorflow as tf
    if status: status.info('Stage 1/6 · Cleaning and preprocessing verified: invalid values removed, 15-minute slots aligned, gaps excluded from windows')
    readiness = training_readiness(merged, minimum_training_rows)
    if not readiness['ready']:
        raise ValueError(
            f"Training requires at least {minimum_training_rows:,} eligible training observations "
            f"after the chronological split and 96-reading windows; available: "
            f"{readiness['train_rows']:,}. Validation and test must each have at least 96 targets. "
            f"{readiness['detail'] or ''}"
        )
    s=_regular(merged)
    arr=s.to_numpy(np.float32)
    n=len(arr);cut=int(n*.70);val_end=int(n*.85)
    if cut<192 or val_end-cut<96 or n-val_end<96:
        raise ValueError('Need enough observations for 70% train / 15% validation / 15% test.')
    if status: status.info('Stage 2/6 · Chronological 70/15/15 split, continuous 96-reading windows and training-only scaling')
    progress.progress(0.10, text='Preparing data and fitting training-only scaler')
    # Refit scaler on TRAINING DATA ONLY to prevent future leakage.
    xm=float(arr[:cut].mean());xs=max(float(arr[:cut].std()),1e-12)
    X,y,starts=_windows(s)
    tr=starts<cut;va=(starts>=cut)&(starts<val_end);te=starts>=val_end
    x=((X-xm)/xs)[...,None].astype(np.float32)
    target=((y-xm)/xs).astype(np.float32)
    # Same single-step input/output LSTM family as original. Train candidate from scratch.
    model=tf.keras.Sequential([tf.keras.layers.Input((96,1)),tf.keras.layers.LSTM(64,return_sequences=True),
        tf.keras.layers.LSTM(32),tf.keras.layers.Dense(1)])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),loss='mse')
    if status: status.info('Stage 3/6 · Training the new LSTM; validation loss is checked after every epoch')
    progress.progress(0.20, text='Training started · epoch 0')
    class Callback(tf.keras.callbacks.Callback):
        def on_epoch_end(self,epoch,logs=None):
            logs=logs or {}
            progress.progress(min(0.75,0.20+0.55*(epoch+1)/epochs),text=f'Epoch {epoch+1}/{epochs} · training loss {logs.get("loss",float("nan")):.4f} · validation loss {logs.get("val_loss",float("nan")):.4f}')
    model.fit(x[tr],target[tr],validation_data=(x[va],target[va]),epochs=epochs,
        batch_size=batch_size,verbose=0,callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=patience,restore_best_weights=True),Callback()])
    if status: status.info('Stage 4/6 · Evaluating on held-out timestamps not used to fit the new model')
    progress.progress(0.79, text='Calculating held-out accuracy and previous-day baseline')
    scaler=(xm,xs,xm,xs)
    test_actual=y[te].astype(float); candidate_pred=_predict(model,scaler,X[te])
    candidate_scores=_scores(test_actual,candidate_pred,capacity)
    baseline_predictions=[]; baseline_actual=[]
    for idx, observed in zip(starts[te], test_actual):
        if idx >= 96 and (s.index[idx] - s.index[idx-96]) == pd.Timedelta(days=1):
            baseline_predictions.append(float(arr[idx-96]));baseline_actual.append(float(observed))
    baseline_scores=_scores(np.asarray(baseline_actual),np.asarray(baseline_predictions),capacity) if baseline_actual else None
    if status: status.info('Stage 5/6 · Comparing new model, existing active model and previous-day baseline')
    progress.progress(0.88, text='Comparing model accuracy on matching held-out observations')
    old_scores=None
    try:
        old_model,old_scalers=_load_model(name)
        old_scores=_scores(test_actual,_predict(old_model,old_scalers,X[te]),capacity)
        del old_model
    except FileNotFoundError:pass
    stamp=_utc();existing=[v for v in available_versions(name) if re.fullmatch(r'v\d+',v)]
    next_number=max([int(v[1:]) for v in existing],default=0)+1
    version=f'v{next_number}'
    folder=depot_dir(name)/'versions'/version;folder.mkdir(parents=True,exist_ok=False)
    model.save(str(folder/'model.keras'))
    np.savez_compressed(folder/'scalers.npz',x_mean=np.array([xm]),x_scale=np.array([xs]),
                        y_mean=np.array([xm]),y_scale=np.array([xs]))
    meta={'depot':name,'version':version,'created':stamp,'train_rows':int(tr.sum()),'minimum_training_rows':minimum_training_rows,'total_valid_rows':int(n),'validation_rows':int(va.sum()),
          'heldout_rows':int(te.sum()),'data_through':str(s.index.max()),'candidate_metrics':candidate_scores,
          'previous_active_metrics':old_scores,'previous_day_baseline_metrics':baseline_scores,'trained_on':'70% chronological training; 15% validation; last 15% held out'}
    (folder/'metadata.json').write_text(json.dumps(meta,indent=2))
    if status: status.success('Stage 6/6 · New model saved as '+version+'; it is not active until you choose Activate')
    progress.progress(1.0,text='Training, evaluation and version save complete')
    del model
    return meta

def activate(name,version):
    if version!='original':
        p=depot_dir(name)/'versions'/version
        if version not in available_versions(name): raise ValueError('Candidate files not found or depot ownership could not be verified.')
    elif name not in BUILTIN:raise ValueError('A new depot has no bundled original model.')
    d=registry();record=d.get(name,{})
    record['active']=version;record['activated_at']=_utc();d[name]=record
    _save_registry(d)

def available_versions(name):
    result=['original'] if name in BUILTIN else []
    folder=depot_dir(name)/'versions'
    if folder.exists():
        for p in sorted(folder.iterdir(), reverse=True):
            if not p.is_dir() or not (p/'model.keras').is_file() or not (p/'scalers.npz').is_file(): continue
            try:
                meta=json.loads((p/'metadata.json').read_text(encoding='utf-8'))
                if meta.get('depot') == name and meta.get('version') == p.name: result.append(p.name)
            except (OSError, ValueError):
                continue
    return result

def version_export(name,version):
    if version=='original':m,s=original_artifacts(name);meta=None
    else:
        d=depot_dir(name)/'versions'/version;m,s,meta=d/'model.keras',d/'scalers.npz',d/'metadata.json'
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.write(m,arcname='model.keras');z.write(s,arcname='scalers.npz')
        if meta is not None and meta.exists():z.write(meta,arcname='metadata.json')
        p=data_path(name)
        if p and p.is_file(): z.write(p,arcname='observations.csv')
    return out.getvalue()

def _compatibility_report(model_name, uploaded):
    """Show explicit data and model checks before allowing evaluation."""
    checks=[]
    def add(item, ok, detail):
        actions = {
            'Required data columns': 'Upload a file containing timestamp and demand_kw columns.',
            'Valid timestamps and non-negative demand': 'Clean invalid timestamps and demand values before evaluation.',
            '15-minute timestamp alignment': 'Apply timestamp corrections and revalidate.',
            'No duplicate timestamps': 'Resolve duplicate timestamps before evaluation.',
            'Continuous 96-step input and target': 'Upload more continuous 15-minute observations; do not fill gaps artificially.',
            'Saved model and scaler files': 'Select another saved model or restore its missing artifacts.',
            'LSTM input shape': 'Select a model with a 96-step, single-feature input.',
            'Scaler parameters': 'Select another model or restore valid matching scaler files.',
            'Model loading': 'Select another saved model or inspect its model and scaler files.',
        }
        checks.append({'Compatibility criterion':item,'Result':'PASS' if ok else 'FAIL','Details':detail,
                       'Recommended Action':'No action required.' if ok else actions.get(item,'Review the failed check.')})
    required={'timestamp','demand_kw'}
    schema=required.issubset(uploaded.columns)
    add('Required data columns',schema,'timestamp and demand_kw required')
    if not schema:
        return False,checks
    timestamps=pd.to_datetime(uploaded.timestamp,errors='coerce')
    values=pd.to_numeric(uploaded.demand_kw,errors='coerce')
    valid=timestamps.notna() & values.notna() & np.isfinite(values) & (values>=0)
    add('Valid timestamps and non-negative demand',bool(valid.all()),f'{int(valid.sum()):,} of {len(uploaded):,} valid rows')
    off_grid=int((timestamps.dropna()!=timestamps.dropna().dt.floor('15min')).sum())
    aligned=off_grid==0
    add('15-minute timestamp alignment',aligned,'All timestamps are aligned to 15-minute boundaries.' if aligned else f'{off_grid:,} timestamps are outside 15-minute boundaries.')
    duplicate=bool(timestamps.dropna().duplicated().any())
    add('No duplicate timestamps',not duplicate,'Duplicate readings must be resolved before evaluation' if duplicate else 'No duplicates detected')
    try:
        X,y,_=_windows(_regular(uploaded))
        add('Continuous 96-step input and target',True,f'{len(y):,} valid evaluation windows of 97 consecutive readings')
    except Exception as exc:
        add('Continuous 96-step input and target',False,str(exc))
    paths=active_paths(model_name)
    exists=all(path.is_file() for path in paths)
    add('Saved model and scaler files',exists,f'{model_name} model artifacts '+('found' if exists else 'not found'))
    if exists:
        try:
            model,scalers=_load_model(model_name)
            shape=model.input_shape
            if isinstance(shape,list):shape=shape[0]
            shape_ok=len(shape)==3 and shape[1]==96 and shape[2]==1
            add('LSTM input shape',shape_ok,f'Model expects {shape}; required (batch, 96, 1)')
            scaler_ok=bool(np.all(np.isfinite(scalers)) and scalers[1]>0 and scalers[3]>0)
            add('Scaler parameters',scaler_ok,'Finite means and positive scales required')
            del model
        except Exception as exc:
            add('Model loading',False,f'Could not inspect saved model: {exc}')
    return all(item['Result']=='PASS' for item in checks),checks


def _model_compatibility(name,uploaded):
    ok,checks=_compatibility_report(name,uploaded)
    return ok,[row['Compatibility criterion']+': '+row['Details'] for row in checks if row['Result']=='FAIL']

def _model_decision(new,previous,baseline):
    """Decision support, not an unsupported accuracy certification."""
    n=float(new['MAE (kW)'])
    comparisons=[]
    if previous and previous.get('MAE (kW)') is not None:
        comparisons.append(('existing active model',float(previous['MAE (kW)'])))
    if baseline and baseline.get('MAE (kW)') is not None:
        comparisons.append(('previous-day baseline',float(baseline['MAE (kW)'])))
    if not comparisons:
        return 'Further validation required', 'No comparable existing-model or previous-day baseline result is available. Review the held-out predictions before activation.'
    failed=[label for label,value in comparisons if n>=value]
    if failed:
        return 'Keep existing model / improve new model', 'The new model does not outperform '+', '.join(failed)+' on held-out MAE. Check data quality, add representative observations, tune epochs and learning rate, and retrain before activation.'
    return 'New model is promising — review before activation', 'The new model has lower held-out MAE than '+ ' and '.join(label for label,_ in comparisons)+'. Review RMSE, peak-event detection and forecast plots before choosing Activate. One-step evaluation does not validate multi-day recursive forecasts.'


def _version_label(version):
    return 'Original saved model' if version=='original' else ('New model '+version.upper() if re.fullmatch(r'v\d+',version) else 'Legacy model · '+version)

def render_setup(selected=None):
    st.title('Depot Setup')
    st.caption('Manage depot data, grid limits and saved LSTM models in one workspace.')
    tab_config, tab_data = st.tabs(['Grid Capacity & Thresholds', 'Add / Update Depot Data & Model'])
    with tab_data:
        st.markdown('### Upload, validate and train')
        st.caption('Upload 15-minute demand data, inspect validation results, evaluate a saved model or explicitly train a new candidate. Training progress appears here; uploading alone never retrains the model.')
        render_upload(embedded=True, selected=selected)
    with tab_config:
        _render_capacity_setup(selected)


def _render_capacity_setup(selected=None):
    names=visible_depots()
    if not names:
        st.info('No depot has been added yet. Select the Add / Update Depot Data & Model tab above to upload and validate your first depot dataset.')
        return
    default=names.index(selected) if selected in names else 0
    name=st.selectbox('Depot to configure',names,index=default,key='fast_setup_depot')
    info=registry().get(name,{})
    overrides=st.session_state.get('depot_threshold_overrides',{})
    ov=overrides.get(name,{})
    cap=float(info.get('capacity_kw',ov.get('capacity_kw',BUILTIN.get(name,17.))))
    cap_value=st.number_input('Grid capacity (kW)',min_value=0.1,value=cap,step=1.,key=f'cfg_cap_{_slug(name)}')
    warning=st.number_input('Warning threshold (kW)',min_value=0.,value=float(ov.get('warning_kw',info.get('warning_kw',round(cap*.8,1)))),step=1.,key=f'cfg_warn_{_slug(name)}')
    if st.button('Save depot configuration',type='primary'):
        if warning>cap_value:st.error('Warning threshold cannot exceed grid capacity.')
        else:
            overrides=dict(overrides);overrides[name]={'capacity_kw':cap_value,'warning_kw':warning}
            st.session_state['depot_threshold_overrides']=overrides
            reg=registry()
            if name in reg:
                reg[name]={**reg[name],'capacity_kw':cap_value,'warning_kw':warning};_save_registry(reg)
            st.session_state['grid_limit']=cap_value
            st.session_state['warn_threshold']=warning
            st.success(f'Saved grid capacity for {name} in this deployment.')

def render_upload(default_mode=None, embedded=False, selected=None):
    if not embedded:
        st.title('Upload & Update Depot Data')
    if not embedded:
        st.caption('Add a new depot, append observations to an existing depot, evaluate the active model, and train a candidate. Your original model is never overwritten.')
    st.markdown("""<style>
    /* Explicit card typography: override app-level -webkit-text-fill-color rules. */
    div.st-key-ov_upload_summary_cards .ov-upload-kpi,
    div.st-key-ov_upload_summary_cards .ov-upload-kpi *,
    .ov-upload-kpi, .ov-upload-kpi * {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        opacity: 1 !important;
        text-shadow: none !important;
    }
    div.st-key-ov_upload_summary_cards .ov-upload-kpi {
        background: #17365D !important;
        border: 2px solid #3478F6 !important;
        border-top-width: 5px !important;
        border-radius: 16px !important;
        min-height: 132px;
        padding: 18px;
    }
    /* Save and evaluate actions: consistent contrast for all button types. */
    div.st-key-ov_depot_card_upload [data-testid="stButton"] button:not(:disabled) {
        background: #2563EB !important;
        border: 1px solid #93B4FF !important;
        color: #FFFFFF !important;
    }
    div.st-key-ov_depot_card_upload [data-testid="stButton"] button:not(:disabled) * {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        opacity: 1 !important;
    }
    div.st-key-ov_depot_card_upload [data-testid="stButton"] button:not(:disabled):hover {
        background: #1D4ED8 !important;
    }
    div.st-key-ov_depot_card_upload [data-testid="stButton"] button:disabled,
    div.st-key-ov_depot_card_upload [data-testid="stButton"] button:disabled * {
        color: #334155 !important;
        -webkit-text-fill-color: #334155 !important;
        opacity: 1 !important;
    }
    /* Expander summary and its arrow remain legible even with global light-theme CSS. */
    div.st-key-ov_depot_card_upload [data-testid="stExpander"] summary,
    div.st-key-ov_depot_card_upload [data-testid="stExpander"] summary *,
    div.st-key-ov_depot_card_manage [data-testid="stExpander"] summary,
    div.st-key-ov_depot_card_manage [data-testid="stExpander"] summary * {
        background: #17365D !important;
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        opacity: 1 !important;
    }
    /* Upload save/evaluate buttons: opaque readable text, including disabled state. */
    div.st-key-ov_depot_card_upload [data-testid="stButton"] button[kind="primary"] {
        background: #2563EB !important; color: #FFFFFF !important;
        border: 1px solid #93B4FF !important;
    }
    div.st-key-ov_depot_card_upload [data-testid="stButton"] button[kind="primary"] * {
        color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important;
    }
    div.st-key-ov_depot_card_upload [data-testid="stButton"] button:disabled {
        background: #E2E8F0 !important; color: #334155 !important;
        opacity: 1 !important;
    }
    div.st-key-ov_depot_card_upload [data-testid="stButton"] button:disabled * {
        color: #334155 !important; -webkit-text-fill-color: #334155 !important;
    }
    /* Depot setup: readable accordion and metric surfaces. */
    div[data-testid="stExpander"]:has(summary) {
        border: 1px solid #3478F6 !important;
        background: #17365D !important;
        border-radius: 16px !important;
    }
    div[data-testid="stExpander"] summary,
    div[data-testid="stExpander"] summary *,
    div[data-testid="stExpander"] [data-testid="stExpanderToggleIcon"] {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        opacity: 1 !important;
    }
    div[data-testid="stExpander"] [data-testid="stExpanderDetails"] {
        background: #17365D !important;
        color: #FFFFFF !important;
    }
    div[data-testid="stExpander"] [data-testid="stExpanderDetails"] p,
    div[data-testid="stExpander"] [data-testid="stExpanderDetails"] label,
    div[data-testid="stExpander"] [data-testid="stExpanderDetails"] [data-testid="stCaptionContainer"] {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        opacity: 1 !important;
    }
    div[data-testid="stExpander"] [data-testid="stExpanderDetails"] [data-baseweb="select"] *,
    div[data-testid="stExpander"] [data-testid="stExpanderDetails"] input {
        color: #112B4A !important;
        -webkit-text-fill-color: #112B4A !important;
    }
    /* Metrics elsewhere in Depot Setup: prevent white-on-light cards. */
    div[data-testid="stMetric"] {
        background: #17365D !important;
        background-image: none !important;
        border: 1px solid #3478F6 !important;
        border-top: 4px solid #3478F6 !important;
        border-radius: 16px !important;
        padding: 16px 18px !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricLabel"],
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] *,
    div[data-testid="stMetric"] [data-testid="stMetricValue"],
    div[data-testid="stMetric"] [data-testid="stMetricValue"] *,
    div[data-testid="stMetric"] [data-testid="stMetricDelta"],
    div[data-testid="stMetric"] [data-testid="stMetricDelta"] * {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        opacity: 1 !important;
    }
    /* Training readiness: navy cards and opaque white metrics, scoped to these four cards only. */
    div.st-key-ov_training_readiness_metrics [data-testid="stMetric"] {
        background: #17365D !important;
        background-image: none !important;
        border: 1px solid #3478F6 !important;
        border-top: 4px solid #3478F6 !important;
        border-radius: 16px !important;
        padding: 16px 18px !important;
        min-height: 142px;
        box-shadow: 0 3px 10px rgba(0, 0, 0, .12);
    }
    div.st-key-ov_training_readiness_metrics [data-testid="stMetric"] [data-testid="stMetricLabel"],
    div.st-key-ov_training_readiness_metrics [data-testid="stMetric"] [data-testid="stMetricLabel"] *,
    div.st-key-ov_training_readiness_metrics [data-testid="stMetric"] [data-testid="stMetricValue"],
    div.st-key-ov_training_readiness_metrics [data-testid="stMetric"] [data-testid="stMetricValue"] *,
    div.st-key-ov_training_readiness_metrics [data-testid="stMetric"] [data-testid="stMetricDelta"],
    div.st-key-ov_training_readiness_metrics [data-testid="stMetric"] [data-testid="stMetricDelta"] * {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        opacity: 1 !important;
        text-shadow: none !important;
    }
    div.st-key-ov_training_readiness_metrics [data-testid="stMetric"] [data-testid="stMetricValue"] {
        font-weight: 750 !important;
    }
    /* Scoped to the Depot Setup workflow cards; controls remain native Streamlit widgets. */
    div.st-key-ov_depot_card_select, div.st-key-ov_depot_card_upload,
    div.st-key-ov_depot_card_models, div.st-key-ov_depot_card_manage {
        background: #102b50 !important; border: 1px solid #2b527d !important;
        border-radius: 16px !important; padding: 20px !important;
        margin: 12px 0 18px !important;
    }
    div.st-key-ov_depot_card_select label, div.st-key-ov_depot_card_upload label,
    div.st-key-ov_depot_card_models label, div.st-key-ov_depot_card_manage label,
    div.st-key-ov_depot_card_select p, div.st-key-ov_depot_card_upload p,
    div.st-key-ov_depot_card_models p, div.st-key-ov_depot_card_manage p,
    div.st-key-ov_depot_card_select h3, div.st-key-ov_depot_card_upload h3,
    div.st-key-ov_depot_card_models h3, div.st-key-ov_depot_card_manage h3,
    div.st-key-ov_depot_card_select h4, div.st-key-ov_depot_card_upload h4,
    div.st-key-ov_depot_card_models h4, div.st-key-ov_depot_card_manage h4 {
        color: #f4f8ff !important;
    }
    div.st-key-ov_depot_card_select [data-testid="stCaptionContainer"] p,
    div.st-key-ov_depot_card_upload [data-testid="stCaptionContainer"] p,
    div.st-key-ov_depot_card_models [data-testid="stCaptionContainer"] p {
        color: #d0e2f2 !important;
    }
    div.st-key-ov_depot_card_upload [data-testid="stMetric"] {
        background: #21466f; border-radius: 12px; padding: 12px;
    }
    div.st-key-ov_depot_card_select [data-testid="stWidgetLabel"] *,
    div.st-key-ov_depot_card_upload [data-testid="stWidgetLabel"] *,
    div.st-key-ov_depot_card_models [data-testid="stWidgetLabel"] *,
    div.st-key-ov_depot_card_select [data-testid="stCheckbox"] *,
    div.st-key-ov_depot_card_upload [data-testid="stCheckbox"] * {color:#ffffff !important;opacity:1 !important;}
    div.st-key-ov_depot_card_upload [data-testid="stMetricValue"],
    div.st-key-ov_depot_card_upload [data-testid="stMetricLabel"] {
        color: #fff !important;
    }
    /* High contrast for every label and message inside dark workflow cards. */
    div[class*="st-key-ov_depot_card_"] [data-testid="stWidgetLabel"],
    div[class*="st-key-ov_depot_card_"] [data-testid="stWidgetLabel"] *,
    div[class*="st-key-ov_depot_card_"] [data-testid="stMarkdownContainer"] > p,
    div[class*="st-key-ov_depot_card_"] [data-testid="stMarkdownContainer"] > p *,
    div[class*="st-key-ov_depot_card_"] [data-testid="stMarkdownContainer"] > h3,
    div[class*="st-key-ov_depot_card_"] [data-testid="stMarkdownContainer"] > h4,
    div[class*="st-key-ov_depot_card_"] [data-testid="stCheckbox"] label span,
    div[class*="st-key-ov_depot_card_"] [data-testid="stRadio"] label span,
    div[class*="st-key-ov_depot_card_"] [data-testid="stCaptionContainer"] p {
        color: #f8fbff !important;
        -webkit-text-fill-color: #f8fbff !important;
        opacity: 1 !important;
    }
    /* Audit heading and caption: solid white on the navy upload card. */
    div.st-key-ov_depot_card_upload [data-testid="stMarkdownContainer"] h5,
    div.st-key-ov_depot_card_upload [data-testid="stMarkdownContainer"] h5 *,
    div.st-key-ov_depot_card_upload [data-testid="stCaptionContainer"],
    div.st-key-ov_depot_card_upload [data-testid="stCaptionContainer"] p,
    div.st-key-ov_depot_card_upload [data-testid="stCaptionContainer"] * {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        opacity: 1 !important;
    }
    /* Light input surfaces must retain dark input text. */
    div[class*="st-key-ov_depot_card_"] input,
    div[class*="st-key-ov_depot_card_"] textarea,
    div[class*="st-key-ov_depot_card_"] [data-baseweb="select"] *,
    div[class*="st-key-ov_depot_card_"] [role="combobox"] {
        color: #14213d !important;
        -webkit-text-fill-color: #14213d !important;
    }
    div[class*="st-key-ov_depot_card_"] [data-testid="stAlert"] *,
    div[class*="st-key-ov_depot_card_"] [data-testid="stExpander"] [data-testid="stExpanderDetails"] * {
        -webkit-text-fill-color: initial;
    }
    </style>""", unsafe_allow_html=True)
    with st.container(key="ov_depot_card_manage"):
        st.markdown("#### Depot management")
        render_depot_management()
    with st.container(key="ov_depot_card_select"):
        st.markdown("#### Step 1 — Select or create a depot")
        names=visible_depots()
        mode = default_mode if default_mode in ('Update existing depot', 'Add new depot') else st.radio('What would you like to do?',('Update existing depot','Add new depot'),horizontal=True)
        if mode=='Update existing depot':
            if not names:
                st.info('No depots available. Add a new depot or restore an archived one.')
                return
            preferred = selected if selected in names else st.session_state.get('optivolt_portfolio_selection')
            if preferred in names and st.session_state.get('_ov_upload_sidebar_seen') != preferred:
                st.session_state['update_existing_name'] = preferred
            st.session_state['_ov_upload_sidebar_seen'] = preferred
            if st.session_state.get('update_existing_name') not in names:
                st.session_state['update_existing_name'] = preferred if preferred in names else names[0]
            name=st.selectbox('Existing depot',names,key='update_existing_name')
        else:
            name=st.text_input('New depot name',key='new_depot_name').strip()
            if name in names: st.warning('This depot exists. Choose Update existing depot.')
        if not name:return
        info=registry().get(name,{})
        capacity=st.number_input('Grid capacity (kW)',min_value=.1,value=float(info.get('capacity_kw',BUILTIN.get(name,17.))),step=1.,key=f'update_capacity_{_slug(name)}')
    with st.container(key="ov_depot_card_upload"):
        st.markdown('#### Step 2 — Upload and validate observations')
        file=st.file_uploader('Upload 15-minute demand observations (CSV or Excel)',type=['csv','xlsx'],key='model_update_file')
        incoming=None;merged=None
        if file is not None:
            try:
                blob=file.getvalue(); raw_upload=read_upload_raw(blob,file.name)
                incoming=parse_upload(blob,file.name)
                st.markdown('##### Data cleaning and preprocessing — audit')
                st.caption('These steps are applied before training. Counts refer to the uploaded file, not the entire merged depot history.')
                audit=preprocessing_audit(raw_upload)
                st.dataframe(pd.DataFrame(audit),hide_index=True,use_container_width=True)
                st.success(f"Preprocessing complete: {len(raw_upload):,} raw readings → {len(incoming):,} cleaned readings.")
                with st.expander('How preprocessing protects the LSTM'):
                    st.markdown('**Continuity:** Only 96-reading inputs with a following target at consecutive 15-minute intervals are used. Missing time slots are not interpolated.\n\n**Splitting:** The data is divided chronologically into 70% training, 15% validation and 15% held-out testing.\n\n**Scaling:** Mean and standard deviation are calculated from the training period only and then applied to validation/test readings to avoid future-data leakage.\n\n**Model training:** The LSTM is trained from scratch only after you select **Train new LSTM model**. Saved models are unchanged until you explicitly activate a new version.')
                st.markdown('**Choose how to save this uploaded file**')
                st.info('To ADD readings: select the same depot, upload a second CSV with later 15-minute timestamps, choose Add, then click the blue Save button below. To REPLACE readings: upload a complete replacement CSV, choose Replace, then click Save. Selecting a radio option alone does not save anything.')
                try:
                    existing_obs = observations(name)
                except FileNotFoundError:
                    existing_obs = pd.DataFrame(columns=['timestamp', 'demand_kw'])
                if not existing_obs.empty:
                    st.caption(f"Currently saved for {name}: {len(existing_obs):,} readings. Latest saved timestamp: {pd.to_datetime(existing_obs.timestamp).max():%Y-%m-%d %H:%M}.")
                else:
                    st.caption(f'No readings are currently saved for {name}. The uploaded file will create the dataset.')
                mode_merge_label=st.radio('How to use these observations?',('Add new readings to existing data','Replace all existing readings'),horizontal=True)
                mode_merge='Append new timestamps' if mode_merge_label=='Add new readings to existing data' else 'Replace dataset'
                merged,new_rows,overlaps=merge_data(name,incoming,mode_merge)
                # Render explicit high-contrast HTML cards instead of st.metric; app-wide
                # theme rules otherwise paint the metric container light and its text white.
                with st.container(key='ov_upload_summary_cards'):
                    a,b,c=st.columns(3)
                    for col,label,value in (
                        (a,'Uploaded valid rows',len(incoming)),
                        (b,'New timestamps to add' if mode_merge=='Append new timestamps' else 'Replacement readings',new_rows),
                        (c,'Total saved rows after update',len(merged)),
                    ):
                        with col:
                            st.markdown(
                                '<div class="ov-upload-kpi" style="background:#17365D!important;color:#FFFFFF!important;'
                                '-webkit-text-fill-color:#FFFFFF!important;'
                                'border:2px solid #3478F6;border-top:5px solid #3478F6;'
                                'border-radius:16px;padding:18px;min-height:132px;">'
                                f'<div style="color:#FFFFFF!important;-webkit-text-fill-color:#FFFFFF!important;font-size:15px;font-weight:650;">{html.escape(label)}</div>'
                                f'<div style="color:#FFFFFF!important;-webkit-text-fill-color:#FFFFFF!important;font-size:36px;font-weight:800;margin-top:10px;">{value:,}</div>'
                                '</div>',unsafe_allow_html=True)
                st.caption(f'{incoming.timestamp.min():%d %b %Y} to {incoming.timestamp.max():%d %b %Y}. Existing timestamps skipped: {overlaps}. Uploading does not retrain automatically.')
                if overlaps and mode_merge=='Append new timestamps':
                    st.info(f'{overlaps:,} uploaded timestamps already exist and will be skipped; existing values will be retained.')
                if mode_merge=='Replace dataset' and not existing_obs.empty:
                    st.warning('Replace will overwrite the saved observation dataset for this depot. Saved LSTM model versions will not be retrained.')
                st.markdown('### Final step — save the uploaded readings')
                st.caption('The numbers above are a preview. Your depot data changes only when you click Save.')
                if new_rows == 0 and mode_merge == 'Append new timestamps':
                    st.info('Nothing new to save: all uploaded timestamps are already stored. Upload readings with later or otherwise missing 15-minute timestamps to append data.')
                if st.button('Save uploaded readings to this depot',type='primary',key='save_uploaded_observations',
                             disabled=(new_rows==0 and mode_merge=='Append new timestamps'),use_container_width=True):
                    save_data(name,merged,capacity)
                    st.success(f'SAVED TO DEPOT — {new_rows:,} readings added or replaced; {len(merged):,} readings now stored for {name}. No model was retrained.')
                st.markdown('#### Step 3 — Select and verify a saved LSTM model')
                st.caption('Bexleyheath is the default reference model. You can select any of the nine UKPN demonstration models. Model compatibility is verified against the uploaded observations before evaluation.')
                model_names=list(BUILTIN)
                chosen_model=st.selectbox('Saved LSTM model to evaluate',model_names,index=model_names.index('Bexleyheath'),key='compat_model_selection')
                correction_key=f'compat_alignment_{_slug(name)}'
                upload_hash=hashlib.sha256(blob).hexdigest()
                corrected=st.session_state.get(correction_key)==upload_hash
                evaluation_data=_regular(incoming).rename('demand_kw').reset_index() if corrected else incoming
                compatible,checks=_compatibility_report(chosen_model,evaluation_data)
                st.markdown('**Compatibility criteria — results**')
                st.dataframe(pd.DataFrame(checks),hide_index=True,use_container_width=True)
                failed=[row for row in checks if row['Result']=='FAIL']
                if failed:
                    with st.container(border=True):
                        st.markdown('**Compatibility issues detected**')
                        st.write(f'{len(checks)-len(failed)} of {len(checks)} checks passed; {len(failed)} failed.')
                        for row in failed:
                            st.write(row['Compatibility criterion'] + ': ' + row['Recommended Action'])
                        if any(row['Compatibility criterion']=='15-minute timestamp alignment' for row in failed):
                            st.caption('Align timestamps by flooring to 15-minute boundaries and averaging overlapping readings. Missing intervals are preserved. This corrects the evaluation dataset only; saved depot data and model weights are unchanged.')
                            if st.button('Apply Corrections & Revalidate',key='apply_compat_alignment',type='primary'):
                                st.session_state[correction_key]=upload_hash
                                st.session_state.pop(f'eval_{_slug(name)}',None)
                                st.rerun()
                if corrected:
                    with st.container(border=True):
                        st.markdown('**Timestamp corrections applied**')
                        st.write(f'{len(incoming):,} cleaned readings → {len(evaluation_data):,} aligned time slots. {len(incoming)-len(evaluation_data):,} overlapping readings consolidated. Missing intervals were not filled.')
                        if compatible:
                            st.success(f'Compatibility issues resolved — all {len(checks)} checks passed.')
                        else:
                            st.warning('Timestamp corrections applied; remaining failed checks must be resolved before evaluation.')
                        st.caption('Corrections apply to the evaluation dataset only. Original upload, saved observations and model weights remain unchanged.')
                if compatible:
                    st.success(f'PASS — {chosen_model} model is technically compatible with the uploaded data. You can evaluate its predictive accuracy below.')
                    if chosen_model != name:
                        st.info(f'This is a transfer evaluation: the {chosen_model} model was trained for another depot. Compatibility does not guarantee good accuracy for {name}. Compare errors against a baseline before deciding to use it.')
                else:
                    st.error('NOT READY — Fix the failed checks above or select another saved model. Evaluation is unavailable until all mandatory checks pass.')
                selected_metrics = _selected_metric_columns()
                if st.button(f'Evaluate {chosen_model} model on uploaded data',disabled=not compatible,key='evaluate_uploaded_model'):
                    with st.spinner(f'Evaluating {chosen_model} saved LSTM on continuous 96-reading input windows'):
                        result, baseline, matched = _evaluate_with_baseline(chosen_model,evaluation_data,capacity)
                    st.session_state[f'eval_{_slug(name)}']={'hash':upload_hash,'corrected':corrected,'model':chosen_model,'scores':result,'baseline':baseline,'matched':matched}
                evaluated=st.session_state.get(f'eval_{_slug(name)}')
                if evaluated and evaluated.get('hash')==upload_hash and evaluated.get('corrected',False)==corrected and evaluated.get('model')==chosen_model:
                    st.markdown(f'**Evaluation results — {chosen_model} saved LSTM**')
                    st.dataframe(pd.DataFrame([{k:evaluated['scores'].get(k) for k in selected_metrics} | {'Observations':evaluated['scores'].get('Observations')}]),hide_index=True,use_container_width=True)
                    if evaluated.get('baseline') and evaluated.get('matched'):
                        st.markdown('**Matched previous-day baseline comparison**')
                        st.dataframe(pd.DataFrame([{'Model':'Saved LSTM', **{k:evaluated['matched'].get(k) for k in selected_metrics}},
                                                   {'Model':'Previous-day baseline', **{k:evaluated['baseline'].get(k) for k in selected_metrics}}]),
                                     hide_index=True,use_container_width=True)
                    verdict, interpretation = _uploaded_model_decision(evaluated.get('matched') or evaluated['scores'], evaluated.get('baseline'))
                    with st.container(border=True):
                        st.markdown('#### Model performance interpretation')
                        st.markdown(f'**{verdict}**')
                        st.write(interpretation)
                        st.caption('Advisory only: these criteria do not certify model safety or multi-day forecasting performance.')
                    st.caption('Technical compatibility is not model approval. Evaluate accuracy against a previous-day baseline and assess multi-day forecasting separately before activation.')
                st.markdown('#### Step 4 — Train a new model using the uploaded observations')
                st.caption('Choose this option to train a separate model from the uploaded/merged data. Your active model stays unchanged until you explicitly activate the new version.')
                training_model = st.radio(
                    'Select forecasting model to train',
                    ['LSTM 1 — Short-term forecasting', 'LSTM 2 — Long-term forecasting', 'Train both models'],
                    key=f'training_model_family_{_slug(name)}',
                    help='LSTM 1 predicts the next 15-minute reading. LSTM 2 uses a separate direct 30-day architecture.')
                short_training_selected = not training_model.startswith('LSTM 2')
                long_training_selected = not training_model.startswith('LSTM 1')
                if long_training_selected:
                    import long_term_lstm as lt
                    _, dates, _, _, counts = lt.prepare(_regular(merged))
                    st.caption(f'LSTM 2: {len(dates)} consecutive complete days · training / validation / test windows: {counts[0]} / {counts[1]} / {counts[2]}. Each partition needs at least 10 windows; approximately 260 continuous days are required.')
                    long_ready = min(counts) >= 10
                    if not long_ready: st.warning('Upload more consecutive complete days to train LSTM 2 without overlapping target partitions.')
                    long_epochs = st.number_input('LSTM 2 maximum epochs',1,60,8,key='long_epochs_'+_slug(name))
                    long_confirm = st.checkbox('Train and preserve existing LSTM 2 versions',key='long_confirm_'+_slug(name))
                    if not short_training_selected and st.button('Train LSTM 2',disabled=not(long_ready and long_confirm),type='primary'):
                        result=lt.train(name,_regular(merged),capacity,int(long_epochs),st.progress(0.))
                        save_data(name,merged,capacity)
                        st.success('LSTM 2 '+result['version']+' saved. Activate below.')
                if short_training_selected:
                    st.caption('Short-term LSTM · 96 historical readings · next 15-minute target · chronological 70/15/15 split.')
                if short_training_selected:
                    minimum_rows = st.slider('Minimum eligible training observations', min_value=1000, max_value=200000,
                                             value=1000, step=1000, key='optivolt_minimum_training_rows',
                                             help='Applies to eligible training targets after the 70/15/15 split and 96-reading windows.')
                    readiness=training_readiness(merged, minimum_rows)
                    st.markdown('**Training dataset eligibility**')
                    with st.container(key='ov_training_readiness_metrics'):
                        r1,r2,r3,r4=st.columns(4)
                        r1.metric('Valid 15-minute rows',f"{readiness['valid_rows']:,}")
                        r2.metric('Eligible training rows',f"{readiness['train_rows']:,} / {minimum_rows:,}")
                        r3.metric('Validation targets',f"{readiness['validation_rows']:,}")
                        r4.metric('Held-out test targets',f"{readiness['test_rows']:,}")
                    st.progress(min(readiness['train_rows']/minimum_rows,1.0),
                                text=f"Training observations: {readiness['train_rows']:,} of {minimum_rows:,} minimum")
                    st.caption('Chronological split: 70% training, 15% validation, 15% held-out test. '
                               'The 96-reading LSTM input windows remain unchanged. '
                               f'At least {minimum_rows:,} eligible training targets are required. '
                               'Uploading data never retrains the saved model.')
                    if readiness['ready']:
                        st.success('PASS — Enough eligible training observations to train a new LSTM.')
                    else:
                        st.warning(f"NOT READY — {max(0,minimum_rows-readiness['train_rows']):,} more eligible training observations needed. "
                                   'Upload additional continuous 15-minute readings. Validation and test each require at least 96 targets.')
                        if readiness['detail']: st.caption(readiness['detail'])
                    epochs=st.number_input('Maximum training epochs',min_value=1,max_value=60,value=8,step=1)
                    confirm=st.checkbox('I want to train a new model and preserve all existing versions')
                    if st.button('Train both models' if long_training_selected else 'Train new LSTM model',disabled=(not confirm or not readiness['ready'] or (long_training_selected and not (long_ready and long_confirm))),type='primary'):
                        if not readiness['ready']:
                            st.error(f'At least {minimum_rows:,} eligible training observations are required.')
                        else:
                            status=st.empty()
                            bar=st.progress(0,text='Stage 1/6 · Preparing training data')
                            with st.spinner('Training and evaluating the new LSTM'):
                                result=train_candidate(name,merged,capacity,int(epochs),bar,status=status,minimum_training_rows=minimum_rows)
                            save_data(name,merged,capacity)
                            st.session_state[f'candidate_{_slug(name)}']=result
                            st.success(f"New model {result['version'].upper()} saved successfully. It is NOT active yet.")
                            if long_training_selected:
                                lt.train(name,_regular(merged),capacity,int(long_epochs),st.progress(0.))
                                st.success('LSTM 2 candidate saved. Activate below.')
                new_model=st.session_state.get(f'candidate_{_slug(name)}')
                if new_model and short_training_selected:
                    st.markdown(f"#### New model {new_model['version'].upper()} — held-out evaluation")
                    rows=[]
                    if new_model.get('previous_active_metrics'):
                        rows.append({'Model':'Existing active model',**new_model['previous_active_metrics']})
                    rows.append({'Model':f"New model {new_model['version'].upper()}",**new_model['candidate_metrics']})
                    if new_model.get('previous_day_baseline_metrics'):
                        rows.append({'Model':'Previous-day baseline',**new_model['previous_day_baseline_metrics']})
                    st.dataframe(pd.DataFrame(rows)[['Model'] + [k for k in selected_metrics if k in pd.DataFrame(rows).columns] + ['Observations']],hide_index=True,use_container_width=True)
                    st.caption('MAE and RMSE: lower is better. R²: closer to 1 is better. Breach recall: higher is better. False alarm ratio: lower is better. Metrics are calculated on held-out observations.')
                    verdict,explanation=_model_decision(new_model['candidate_metrics'],new_model.get('previous_active_metrics'),new_model.get('previous_day_baseline_metrics'))
                    if verdict.startswith('Keep'):st.warning('**'+verdict+'** · '+explanation)
                    else:st.info('**'+verdict+'** · '+explanation)
                    st.markdown('**Next step:** Review the comparison, then choose a model version below. Activating a model is always a separate action.')
                    if st.button('Demand Prediction →', type='primary', key=f'prediction_after_training_{_slug(name)}'):
                        destination=st.session_state.get('_optivolt_pages_by_section',{}).get('📈 Demand Forecast')
                        if destination is not None:
                            st.switch_page(destination)
                        else:
                            st.info('Demand Prediction is available from the sidebar after activating a saved model.')
            except Exception as exc:
                st.error(f'Data operation failed: {exc}')
    with st.container(key="ov_depot_card_models"):
        st.markdown('#### Model version control')
        versions=available_versions(name)
        active=registry().get(name,{}).get('active','original')
        active_ok=active in versions and all(p.is_file() for p in active_paths(name))
        active_label=_version_label(active) if active_ok else 'Not activated / files unavailable'
        st.markdown(f'**Selected depot: {name}**')
        st.write(f'Active model: **{active_label}**')
        if not active_ok and versions:
            st.warning('A saved model is available. Select and activate it to enable forecasting and planning.')
        if versions:
            choice=st.selectbox('Choose model version',versions,index=versions.index(active) if active in versions else 0,format_func=_version_label,key=f'activate_version_{_slug(name)}')
            if st.button(f'Activate {_version_label(choice)} for {name}',disabled=choice==active and active_ok,type='primary',key=f'activate_action_{_slug(name)}'):
                try:
                    activate(name,choice)
                    st.rerun()
                except (ValueError,OSError) as exc:
                    st.error(f'Activation failed: {exc}')
            if st.button('Keep current active version'):
                st.info('No changes made to the active model.')
            # Building a ZIP on every widget interaction made the upload page slow.
            # Prepare it only when requested; the user can then download it.
            backup_key=f'prepared_backup_{_slug(name)}'
            version_key=f'{choice}|{model_revision(name)}|{dataset_revision(name)}'
            prepared=st.session_state.get(backup_key)
            if st.button('Prepare model and data backup', key=f'prepare_backup_{_slug(name)}'):
                with st.spinner('Preparing downloadable model and observations'):
                    prepared={'version':version_key,'bytes':version_export(name,choice)}
                    st.session_state[backup_key]=prepared
            if prepared is not None and prepared.get('version')==version_key:
                st.download_button('Download selected model and data for permanent backup',
                                   prepared['bytes'],file_name=f'{re.sub(r"[^A-Za-z0-9_-]", "_", name)}_{choice}_backup.zip',
                                   mime='application/zip',key=f'download_backup_{_slug(name)}')
        else:
            st.info('New depot has no saved model yet. Upload data and train a new model before activation.')

    import long_term_lstm as lt
    lt.render_versions(name)

@st.cache_resource(show_spinner=False,max_entries=16)
def _cached_active_model(name, revision):
    # Compile the inference graph only once for each saved-model revision.
    # This avoids TensorFlow tracing on every horizon change and rerun.
    import tensorflow as tf
    model, scalers = _load_model(name)
    @tf.function(input_signature=[tf.TensorSpec((1,96,1),tf.float32)])
    def inference_step(x):
        return model(x, training=False)
    return inference_step, scalers

@st.cache_data(show_spinner=False,max_entries=32)
def _cached_forecast(name,model_rev,data_rev,hours,run_id=0):
    # Each Generate click supplies a new run_id, bypassing old forecast results.
    import tensorflow as tf
    inference_step,(xm,xs,ym,ys)=_cached_active_model(name,model_rev)
    df=observations(name)
    history=_regular(df)
    window=history.iloc[-96:].to_numpy(np.float32).copy()
    if len(window)!=96:raise ValueError('At least 96 observations required')
    if (history.index[-1]-history.index[-96]) != pd.Timedelta(minutes=95*15):
        raise ValueError('The latest 24-hour input window contains a gap. Upload consecutive 15-minute records.')
    num=int(hours*4); forecast=np.empty(num,float)
    for i in range(num):
        scaled=((window-xm)/xs).reshape(1,96,1)
        value=float(inference_step(tf.convert_to_tensor(scaled,dtype=tf.float32)).numpy().reshape(-1)[0])*ys+ym
        value=max(value,0.)
        forecast[i]=value
        window[:-1]=window[1:];window[-1]=value
    dates=pd.date_range(history.index.max()+pd.Timedelta(minutes=15),periods=num,freq='15min')
    return history.tail(96*2),pd.Series(forecast,index=dates)

@st.cache_data(show_spinner=False,max_entries=48)
def _cached_synthetic_forecast(name, model_rev, data_rev, start_date, growth_pct, hours, run_id=0):
    """Run saved LSTM on a synthetic seed; run_id forces fresh inference on click."""
    import tensorflow as tf
    from future_simulation import synthetic_seed

    seed = synthetic_seed(observations(name), start_date, float(growth_pct))
    inference_step, (xm, xs, ym, ys) = _cached_active_model(name, model_rev)
    window = seed.to_numpy(dtype=np.float32).copy()
    forecast = np.empty(int(hours * 4), dtype=float)
    for i in range(len(forecast)):
        scaled = ((window - xm) / xs).reshape(1, 96, 1)
        result = inference_step(tf.convert_to_tensor(scaled, dtype=tf.float32))
        value = max(0.0, float(result.numpy().reshape(-1)[0]) * ys + ym)
        forecast[i] = value
        window[:-1] = window[1:]
        window[-1] = value
    times = pd.date_range(pd.Timestamp(start_date), periods=len(forecast), freq='15min')
    return seed, pd.Series(forecast, index=times, name='LSTM simulated-scenario forecast (kW)')




def _sixty_day_profile(name, target_times, growth_pct=0, forecast_hours=720):
    """Historical weekly quarter-hour profile, using up to the latest 60 full days.

    This is a statistical planning profile, not an LSTM trained with 5,760 inputs.
    """
    historical = _regular(observations(name)).sort_index()
    last = historical.index[-1]
    required_days = 14 if forecast_hours <= 168 else 28 if forecast_hours <= 336 else 60
    cutoff = last - pd.Timedelta(days=60)
    recent = historical.loc[historical.index > cutoff].dropna()
    if (recent.empty or (recent.index[-1] - recent.index[0]) < pd.Timedelta(days=required_days-1)
            or len(recent) < (required_days-1)*96):
        raise ValueError(f'A {forecast_hours // 24}-day hybrid planning forecast needs approximately {required_days} days of historical 15-minute readings. Upload more depot data.')
    # A weekday/quarter-hour profile retains weekly charging patterns.
    keys = pd.MultiIndex.from_arrays(
        [recent.index.dayofweek, recent.index.hour * 4 + recent.index.minute // 15]
    )
    medians = pd.Series(recent.to_numpy(dtype=float), index=keys).groupby(level=[0, 1]).median()
    fallback = recent.groupby(recent.index.hour * 4 + recent.index.minute // 15).median()
    overall = float(recent.median())
    values = np.array([
        float(medians.get((t.dayofweek, t.hour * 4 + t.minute // 15),
                          fallback.get(t.hour * 4 + t.minute // 15, overall)))
        for t in target_times
    ], dtype=float)
    return np.maximum(0.0, values * (1.0 + float(growth_pct) / 100.0))


@st.cache_data(show_spinner=False, max_entries=24)
def _cached_extended_forecast(name, model_rev, data_rev, hours, start_date=None, growth_pct=0, run_id=0):
    """Saved 96-input LSTM for 72h, then 60-day historical profile for planning."""
    short_hours = min(int(hours), 72)
    if start_date is None:
        hist, short = _cached_forecast(name, model_rev, data_rev, short_hours, run_id=run_id)
    else:
        hist, short = _cached_synthetic_forecast(
            name, model_rev, data_rev, str(start_date), int(growth_pct), short_hours, run_id=run_id
        )
    remaining = int(hours * 4) - len(short)
    if remaining <= 0:
        return hist, short
    future_index = pd.date_range(short.index[-1] + pd.Timedelta(minutes=15),
                                 periods=remaining, freq='15min')
    profile = _sixty_day_profile(name, future_index, growth_pct if start_date is not None else 0, forecast_hours=int(hours))
    extended = pd.Series(profile, index=future_index, name='Historical demand profile (kW)')
    return hist, pd.concat([short, extended])


def render_fast_forecast(name):
    """Fast LSTM forecast with transparent operational and future scenario modes.

    Future scenarios use a labelled synthetic 24-hour input created from historical profiles.
    """
    import plotly.graph_objects as go
    from datetime import date, timedelta
    st.markdown('''<style>
    /* Local contrast overrides for the two forecast explanation headers. */
    section[data-testid="stMain"] :is(.st-key-ov_forecast_methods_contrast,.st-key-ov_forecast_date_contrast) [data-testid="stExpander"] summary:is(summary,#ov-contrast-override) {
        background:#edf3fa!important;color:#17365d!important;-webkit-text-fill-color:#17365d!important;
    }
    section[data-testid="stMain"] :is(.st-key-ov_forecast_methods_contrast,.st-key-ov_forecast_date_contrast) [data-testid="stExpander"] summary:is(summary,#ov-contrast-override) * {
        color:#17365d!important;-webkit-text-fill-color:#17365d!important;
    }
    section[data-testid="stMain"] :is(.st-key-ov_forecast_methods_contrast,.st-key-ov_forecast_date_contrast) [data-testid="stExpander"] summary:is(summary,#ov-contrast-override) svg {fill:currentColor!important;}
    /* Compact, high-contrast styling for the demand forecasting page. */
    div[data-testid="stAppViewContainer"] {background: linear-gradient(160deg,#F1F6FF 0%,#F8FAFF 55%,#EDF9F7 100%);}
    div[data-testid="stAppViewContainer"] h1 {color:#12366B !important; letter-spacing:-.03em;}
    div[data-testid="stAppViewContainer"] h2,div[data-testid="stAppViewContainer"] h3 {color:#164579 !important;}
    div[data-testid="stAppViewContainer"] label,div[data-testid="stAppViewContainer"] p,
    div[data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] {color:#253B57;}
    div[data-testid="stVerticalBlock"] {gap:.65rem;}
    div[data-testid="stElementContainer"] {margin-bottom:0 !important;}
    div[data-testid="stAppViewContainer"] [data-testid="stMetric"] {background:linear-gradient(135deg,#E6F1FF,#EFFBFC);border:1px solid #B9D5F6;border-top:4px solid #2563EB;border-radius:14px;padding:14px 16px;}
    div[data-testid="stMetricValue"] {color:#102E54 !important;}
    div[data-testid="stMetricLabel"] {color:#25466D !important;}
    div[data-testid="stAppViewContainer"] button[kind="primary"] {background:#1857B8;color:white;border-radius:10px;}
    div[data-testid="stDataFrame"] {border:1px solid #B9D5F6;border-radius:10px;}
    .optivolt-summary {background:linear-gradient(100deg,#DDEBFF,#DDF5F1);color:#12385C;
      padding:13px 17px;border-radius:12px;border-left:5px solid #1679BD;font-size:15px;line-height:1.45;}
    /* A denser dashboard rhythm: avoid oversized empty bands. */
    div[data-testid="stMainBlockContainer"] {padding-top:1.15rem!important;padding-bottom:1.5rem!important;}
    div[data-testid="stMainBlockContainer"] > div {gap:.45rem!important;}
    div[data-testid="stVerticalBlock"] {gap:.42rem!important;}
    div[data-testid="stHorizontalBlock"] {gap:.8rem!important;}
    div[data-testid="stWidgetLabel"] {margin-bottom:.15rem!important;}
    div[data-testid="stRadio"] [role="radiogroup"] {gap:.35rem!important;}
    div[data-testid="stExpander"] {border:1px solid #bfd6ef;border-radius:12px;background:#f6faff;}
    div[data-testid="stAppViewContainer"] h1 {font-size:2rem!important;margin:.15rem 0 .35rem!important;}
    div[data-testid="stAppViewContainer"] h2,div[data-testid="stAppViewContainer"] h3 {font-size:1.22rem!important;margin:.45rem 0 .2rem!important;}
    div[data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] {font-size:.85rem!important;}
    div[data-testid="stAppViewContainer"] [data-testid="stDataFrame"] {box-shadow:0 5px 16px rgba(16,52,91,.07);overflow:hidden;}
    div[data-testid="stAppViewContainer"] [data-testid="stDataFrame"] * {color:#102a4a!important;}
    div[data-testid="stAppViewContainer"] [data-testid="stMetric"] {padding:10px 14px!important;}
    /* Strong white-on-blue section titles: override the page-wide heading rules. */
    div[data-testid="stAppViewContainer"] .ov-hero h1,
    div[data-testid="stAppViewContainer"] .opt-diag-hero h3 {color:#FFFFFF!important;-webkit-text-fill-color:#FFFFFF!important;text-shadow:0 1px 2px rgba(0,0,0,.15);}
    div[data-testid="stAppViewContainer"] .ov-section,
    div[data-testid="stAppViewContainer"] .ov-section strong,
    div[data-testid="stAppViewContainer"] .ov-section small {color:#FFFFFF!important;-webkit-text-fill-color:#FFFFFF!important;}
    div[data-testid="stAppViewContainer"] .opt-diag-hero p {color:#F0FBFF!important;-webkit-text-fill-color:#F0FBFF!important;}
    /* Stronger header contrast for Streamlit's dataframe grid. */
    div[data-testid="stDataFrame"] [role="columnheader"],
    div[data-testid="stDataFrame"] [role="columnheader"] *,
    div[data-testid="stDataFrame"] [data-testid="stDataFrameResizable"] {color:#102A4A!important;font-weight:800!important;}
    div[data-testid="stDataFrame"] [role="gridcell"],
    div[data-testid="stDataFrame"] [role="gridcell"] * {color:#102A4A!important;font-weight:650!important;}
    /* Compact forecast settings card. */
    div[data-testid="stVerticalBlockBorderWrapper"] {border-radius:12px;}
    div[data-testid="stVerticalBlockBorderWrapper"] > div {padding-top:.65rem!important;padding-bottom:.65rem!important;}
    div[data-testid="stRadio"] [role="radiogroup"] {gap:1rem!important;}
    .ov-hero {background:#082D5C;color:#fff;
      border-radius:16px;padding:17px 23px;margin:0 0 9px;box-shadow:0 8px 22px rgba(14,53,100,.16);}
    .ov-hero h1 {font-size:1.85rem!important;color:#fff!important;background:transparent!important;margin:0 0 4px!important;line-height:1.1!important;display:flex;align-items:center;gap:12px;}
    .ov-hero h1 span {color:#fff!important;background:transparent!important;-webkit-text-fill-color:#fff!important;}
    .ov-hero h1 svg {width:27px;height:34px;flex:none;fill:#fff;display:block;}
    .ov-hero h1::selection,.ov-hero h1 span::selection {background:transparent;color:#fff;}
    .ov-hero p {color:#eaf7ff!important;margin:0!important;font-size:.94rem;}
    .ov-section {background:linear-gradient(105deg,#163e77,#0c8290);color:#fff;
      padding:8px 13px;border-radius:10px;margin:6px 0 3px;display:flex;align-items:center;gap:10px;
      box-shadow:0 5px 15px rgba(18,61,109,.13);}
    .ov-section strong {font-size:1.08rem;color:#fff!important;letter-spacing:.005em;}
    .ov-section small {font-size:.83rem;color:#e6f8ff!important;margin-left:auto;}
    .ov-pill {display:inline-block;background:#dff5f3;border:1px solid #8acbc6;border-radius:20px;
      padding:3px 10px;color:#11565c;font-weight:700;font-size:.8rem;}
    .ov-period {background:#e9f2ff;border-left:4px solid #2465c8;border-radius:10px;
      padding:9px 13px;color:#17365d;margin:4px 0;font-size:.92rem;}
    </style>''', unsafe_allow_html=True)
    st.markdown('''<div class="ov-hero"><h1><svg viewBox="0 0 24 32" aria-hidden="true"><path d="M13.9 0 1.8 17.2h8.1L7.6 32 22.2 12.4h-8.4L13.9 0z"/></svg><span>Demand Forecast</span></h1><p>Configure demand predictions and grid capacity</p></div>''', unsafe_allow_html=True)
    v = registry().get(name, {})
    display_version = _version_label(v.get("active", "original")) if all(p.is_file() for p in active_paths(name)) else "Not activated / unavailable"
    st.markdown(f'<span class="ov-pill">Depot: {html.escape(name)} · Model: {html.escape(display_version)}</span>', unsafe_allow_html=True)

    # Registered depots: explain readiness before presenting forecast controls.
    if name not in BUILTIN:
        from streamlit.components.v1 import html as readiness_frame
        source = data_path(name)
        model_file, scaler_file = active_paths(name)
        model_ready = model_file.is_file() and scaler_file.is_file()
        data_ready = False
        count = 0
        try:
            if source is not None and source.is_file():
                series = _regular(observations(name))
                count = len(series)
                if count >= 97:
                    _windows(series)
                    data_ready = True
        except (ValueError, OSError, KeyError, TypeError):
            pass
        import long_term_lstm as lt
        ready = data_ready and (model_ready or lt.model_available(name))
        status = 'Forecasting prerequisites available' if ready else 'Model or data preparation required'
        detail = ('Choose a forecast horizon below. Additional history may be required for extended forecasts.' if ready else
                  'Open Depot Setup, choose Add / Update Depot Data & Model, select this depot and activate an existing saved model. Train a candidate only if none is available.' if not model_ready else
                  'Upload or correct historical observations in Depot Setup before forecasting.')
        rows = [('Historical readings', f'{count:,} regularised readings'),
                ('Short-term input check', 'Passed' if data_ready else 'Needs attention'),
                ('Saved LSTM 1 and scaler', 'Available' if model_ready else 'Not available'), ('Saved LSTM 2', 'Available' if lt.model_available(name) else 'Not available')]
        cells = ''.join('<div class="tile"><small>'+html.escape(k)+'</small><strong>'+html.escape(val)+'</strong></div>' for k,val in rows)
        readiness_frame('<!doctype html><html><head><style>body{margin:0;font:15px/1.4 Arial,sans-serif;color:white}.panel{background:#102b4d;border-radius:15px;padding:18px;box-sizing:border-box}h2{color:#91e5dd;margin:0 0 5px;font-size:21px}.tiles{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:9px;margin:12px 0}.tile{background:#214465;padding:12px;border-radius:9px}small,strong{display:block}small{color:#bdebe8}strong{margin-top:5px}p{margin:8px 0 0;color:#e5efff}</style></head><body><div class="panel"><h2>Depot Model Readiness</h2>'+html.escape(str(name))+' · '+html.escape(status)+'<div class="tiles">'+cells+'</div><p>'+html.escape(detail)+'</p></div></body></html>', height=340, scrolling=True)
        if not ready:
            if st.button('Go to Depot Setup', type='primary', use_container_width=True, key=f'readiness_setup_{_slug(name)}'):
                destination = st.session_state.get('_optivolt_pages_by_section', {}).get('🏢 Depots Setup')
                if destination is not None:
                    st.switch_page(destination)
                else:
                    st.info('Open Depot Setup from the sidebar and select this depot.')
            st.caption('Forecasting remains unavailable until the required data and model files are present. No model is trained automatically.')
            st.session_state.pop(f'run_fast_forecast_{_slug(name)}_result', None)
            return

    st.markdown(
        '<div class="ov-section"><strong>⚙️ Forecast settings</strong>'
        '<small>Purpose · horizon · capacity · method</small></div>',
        unsafe_allow_html=True,
    )
    # Widget callbacks run before Streamlit redraws the page. Selecting 30 days
    # automatically chooses the only purpose supported by the direct LSTM 2.
    purpose_key = f'forecast_purpose_{_slug(name)}'
    horizon_key = f'fast_horizon_{_slug(name)}'
    forecast_run_key = f'run_fast_forecast_{_slug(name)}'

    def _on_horizon_change():
        if st.session_state.get(horizon_key) == 720:
            st.session_state[purpose_key] = 'Forecast after latest observations'
        st.session_state[forecast_run_key] = False
        st.session_state.pop(f'{forecast_run_key}_result', None)

    def _on_purpose_change():
        st.session_state[forecast_run_key] = False
        st.session_state.pop(f'{forecast_run_key}_result', None)

    with st.container(border=True):
        import long_term_lstm
        long_term_ready = long_term_lstm.model_available(name)
        short_ready = all(p.is_file() for p in active_paths(name))
        choices = ['Automatic selection', 'LSTM 1 / hybrid', 'LSTM 2 — Long-term forecast']
        model_key = f'forecast_model_choice_{_slug(name)}'
        selected_model = st.selectbox('Forecasting model', choices, key=model_key,
            index=2 if long_term_ready and not short_ready else 0,
            on_change=_on_purpose_change)
        direct = selected_model == choices[2] or (selected_model == choices[0] and long_term_ready and not short_ready)
        if direct:
            hours = 720
            mode = 'Forecast after latest observations'
            st.caption('LSTM 2: 30 days, starting immediately after the latest observed reading.')
        else:
            mode = st.radio('Forecast purpose', ['Future demand prediction', 'Forecast after latest observations'], key=purpose_key, horizontal=True, on_change=_on_purpose_change)
            hours = st.selectbox('Forecast horizon', [2, 4, 6, 12, 24, 48, 72, 168, 336, 720], index=4, format_func=lambda h: f'{h // 24} days' if h >= 168 else f'{h} hours', key=horizon_key, on_change=_on_horizon_change)
        capacity = st.number_input('Grid capacity (kW)', min_value=.1, value=float(v.get('capacity_kw', BUILTIN.get(name, 17.))), step=1., key=f'fast_grid_{_slug(name)}')
        scenario_selected = mode.startswith('Future demand prediction')
        if direct or (selected_model == choices[0] and hours == 720 and long_term_ready and not scenario_selected):
            method = 'Dedicated 30-day LSTM (trained)'
            model_title = 'LSTM 2 — Long-term forecast'
        else:
            method = 'Existing LSTM + historical profile'
            model_title = 'Hybrid Demand Forecast' if hours > 72 else 'LSTM 1 — Short-term forecast'

        if method.startswith('Dedicated'):
            explanation = 'The saved LSTM 2 generates a direct 30-day forecast from the latest observed demand.'
        elif hours > 72:
            explanation = 'Combines short-term LSTM 1 predictions (first 72 hours) with historical demand profiles for the remaining period. The hybrid method is not independently validated by the LSTM 1 evaluation.'
        elif scenario_selected:
            explanation = 'LSTM 1 uses historical-pattern input for the selected future start date.'
        else:
            explanation = 'LSTM 1 generates a short-term recursive forecast from the latest observed demand.'
        if hours == 720 and not long_term_ready and not direct:
            explanation += ' LSTM 2 is unavailable for this depot; the hybrid method is used instead.'
        elif hours == 720 and scenario_selected:
            explanation += ' To use LSTM 2, select Forecast from latest recorded demand.'
        from streamlit.components.v1 import html as _method_frame
        _method_frame(
            '<!doctype html><html><head><meta charset="utf-8"><style>'
            'body{margin:0;font:15px/1.45 Arial,sans-serif;color:#fff}'
            '.method{background:#17365D;border-left:4px solid #3478F6;'
            'border-radius:10px;padding:12px 14px;box-sizing:border-box}'
            '.label{color:#8ce2d8;font-size:13px;font-weight:bold;margin:5px 0}'
            'p{margin:0;color:#d3e2f4}</style></head><body><div class="method">'
            '<strong>Selected method: ' + html.escape(model_title) + '</strong>'
            '<div class="label">Forecasting method</div><p>'
            + html.escape(explanation) + '</p></div></body></html>',
            height=150, scrolling=True,
        )
    import html as _html
    import math as _math
    from lstm_evaluation_cards import load_evidence
    try:
        _records = load_evidence(name)
    except (OSError, ValueError, KeyError, TypeError):
        _records = []
    from forecast_outlook_cards import render_reliability
    _long = method.startswith('Dedicated')
    _idx = int(_long)
    _base, _risk = (_records[_idx][1], _records[_idx][2]) if len(_records) > _idx else ({}, {})
    _version = v.get('active_long' if _long else 'active', 'original')
    _matching = name in BUILTIN and data_path(name) == _builtin_file(name) and _version == 'original'
    _saved = None
    if _version != 'original' and re.fullmatch(r'v[0-9]+', str(_version)):
        try:
            _folder = depot_dir(name) / ('long_versions' if _long else 'versions') / _version
            _meta = json.loads((_folder / 'metadata.json').read_text(encoding='utf-8'))
            if _meta.get('depot') == name and _meta.get('version') == _version and (_folder / 'model.keras').is_file() and (_long or (_folder / 'scalers.npz').is_file()):
                _saved = _meta
        except (OSError, ValueError, TypeError):
            pass
    render_reliability(_long, _base if _matching else {}, _risk if _matching else {},
                       scenario_selected or (hours > 72 and not _long), hours, saved=_saved)
    with st.container(key="ov_forecast_methods_contrast"):
        with st.expander('Forecast methods and limitations', expanded=False):
            st.write('LSTM 1 uses recursive predictions up to 72 hours. Extended hybrid forecasts use historical profiles after that. LSTM 2 provides a direct 30-day forecast after the latest observations when available. These are different evaluation scopes, not a matched comparison.')
    with st.container(border=True, key="ov_forecast_date_contrast"):
        st.markdown('<div class="ov-section"><strong>Forecast configuration</strong><small>Selected depot · prediction date</small></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="ov-period"><strong>Selected depot:</strong> {_html.escape(str(name))} · <strong>Forecast horizon:</strong> {int(hours)} hours</div>', unsafe_allow_html=True)
        scenario = mode.startswith('Future demand prediction')
        future_date = None
        growth_pct = 0
        if scenario:
            future_date = st.date_input('Prediction start date',
                value=date.today() + timedelta(days=1), min_value=date.today(),
                key=f'future_prediction_start_{_slug(name)}')
            with st.expander('How the future prediction is generated', expanded=False):
                st.write('The saved LSTM uses a historical-pattern input for the day before the selected date, with no assumed demand growth. This input is not measured future demand.')
                if hours > 72:
                    st.write('The first 72 hours use recursive LSTM predictions; the remaining period uses historical demand profiles. This is a hybrid forecast.')
                st.write('For fleet growth assumptions, use Fleet Growth & Capacity Planning.')

    # Always render the action, including for newly added depots and after a
    # forecast has already been generated. Check prerequisites without loading TF.
    key = f'run_fast_forecast_{_slug(name)}'
    missing = []
    source = data_path(name)
    if source is None or not source.is_file():
        missing.append('Upload demand observations for this depot.')
    else:
        try:
            usable = _regular(observations(name))
            if len(usable) < 97:
                missing.append('At least 97 continuous 15-minute readings are needed.')
            elif not method.startswith('Dedicated'):
                try:
                    _windows(usable)
                except ValueError:
                    missing.append('At least 97 consecutive 15-minute readings are needed.')
        except (ValueError, OSError) as exc:
            missing.append(f'Check the depot observations: {exc}')
    if method.startswith('Dedicated'):
        if not long_term_ready:
            missing.append('The saved long-term LSTM 2 is unavailable for this depot.')
    else:
        model_path, scaler_path = active_paths(name)
        if not model_path.is_file() or not scaler_path.is_file():
            missing.append('No saved LSTM 1 model and scaler are available for this depot. Train and activate a compatible model in Depot Setup.')

    if missing:
        st.info('Forecast unavailable: ' + ' '.join(missing))
    result_key = f'{key}_result'
    settings_signature = (
        name, method, int(hours), bool(scenario), str(future_date),
        int(growth_pct) if scenario else None,
        float(capacity), model_revision(name), dataset_revision(name), long_term_lstm.artifact_revision(name),
    )
    with st.container(border=True):
        st.caption(f'Generate a new {int(hours)}-hour forecast ({int(hours)*4:,} quarter-hour readings) using the selected depot and saved model.')
        clicked = st.button('Generate forecast', type='primary', use_container_width=True,
                            key=f'generate_{_slug(name)}', disabled=bool(missing))
    if missing:
        st.session_state.pop(result_key, None)
        return
    if clicked:
        # Calculate only on an actual button click, never on a Streamlit rerun.
        started = time.perf_counter()
        try:
            with st.spinner('Generating forecast…'):
                if method.startswith('Dedicated'):
                    hist, pred = long_term_lstm.forecast(name, _regular(observations(name)), int(hours))
                elif scenario:
                    hist, pred = _cached_extended_forecast(
                        name, model_revision(name), dataset_revision(name), int(hours),
                        str(future_date), int(growth_pct), run_id=time.perf_counter_ns())
                else:
                    hist, pred = _cached_extended_forecast(
                        name, model_revision(name), dataset_revision(name), int(hours),
                        run_id=time.perf_counter_ns())
                remaining = 1.5 - (time.perf_counter() - started)
                if remaining > 0:
                    time.sleep(remaining)
            expected = int(hours) * 4
            idx = pd.DatetimeIndex(pd.to_datetime(pred.index))
            if len(pred) != expected or not idx.equals(pd.date_range(idx[0], periods=expected, freq='15min')) or not np.isfinite(np.asarray(pred, dtype=float)).all():
                raise ValueError(f'Expected {expected} consecutive 15-minute predictions for {hours} hours; received {len(pred)}. No forecast saved.')
            st.session_state[result_key] = (settings_signature, hist, pred)
        except Exception as exc:
            st.session_state.pop(result_key, None)
            st.error(f'Forecast unavailable: {exc}')
            return

    saved = st.session_state.get(result_key)
    if saved is None or saved[0] != settings_signature:
        st.session_state.pop(result_key, None)
        st.info(f'Generate forecast to calculate results for the selected {int(hours)}-hour window. Previously saved forecasts are not displayed here.')
        return
    _, hist, pred = saved
    if len(pred) != int(hours)*4:
        st.session_state.pop(result_key, None)
        st.error('Saved result does not match the selected horizon. Generate forecast again.')
        return
    st.caption(f'Calculated forecast: {int(hours)} hours · {len(pred):,} readings · {pred.index[0]:%d %b %Y %H:%M} to {(pred.index[-1]+pd.Timedelta(minutes=15)):%d %b %Y %H:%M} (end exclusive).')
    if scenario:
        seed = hist
    try:
        if scenario:
            period_label = f"{hours // 24} days" if hours >= 48 and hours % 24 == 0 else f"{hours} hours"
            st.markdown(f'<div class="ov-period"><strong>Prediction period · {period_label}</strong> &nbsp; {pred.index[0]:%d %b %Y %H:%M} – {(pred.index[-1] + pd.Timedelta(minutes=15)):%d %b %Y %H:%M} (end exclusive)</div>', unsafe_allow_html=True)
            if method.startswith('Dedicated'):
                st.caption('**Forecast method: LSTM 2 — Long-term forecast.** '
                           'A 30-day forecast using the saved long-term model.')
            elif hours > 72:
                st.caption(f'**Forecast method: LSTM 1 — Hybrid forecast.** '
                           f'A {hours // 24}-day future-demand simulation using historical depot '
                           'patterns without assumed demand growth.')
            else:
                st.caption(f'**Forecast method: LSTM 1 — Short-term forecast.** '
                           f'Future-demand simulation using historical depot patterns and '
                           'no assumed demand growth.')

        else:
            st.caption(f'Latest observed demand: {hist.index[-1]:%d %b %Y %H:%M}. '
                       'Predictions begin at the next 15-minute interval.')
            if hist.index[-1] < pd.Timestamp.now() - pd.Timedelta(days=7):
                st.warning('These depot observations are not recent. This is a historical continuation, '
                           'not a current operational forecast. Upload recent readings to forecast from today.')

        import forecast_results_store
        try:
            _saved_payload = forecast_results_store.save(
                name, pred, capacity,
                'LSTM 2 · 30-day forecast' if method.startswith('Dedicated')
                else ('LSTM 1 · hybrid forecast' if hours > 72
                      else 'LSTM 1 · short-term forecast'),
                model_version=(long_term_lstm.active_version(name) if method.startswith('Dedicated') else registry().get(name, {}).get('active', 'original')),
                model_revision=(long_term_lstm.artifact_revision(name) if method.startswith('Dedicated') else model_revision(name)), dataset_revision=dataset_revision(name),
            )
            _saved_again = forecast_results_store.load(name)
            if _saved_again is None or forecast_results_store.forecast_reference(_saved_again) != forecast_results_store.forecast_reference(_saved_payload):
                st.error('The forecast was generated but could not be verified in shared storage. Planning, Alerts and Reports may not have it.')
            else:
                _ref = forecast_results_store.forecast_reference(_saved_again)
                st.success(f'Forecast saved and storage verified for {name} (not accuracy validation). Shared forecast reference: {_ref}. Planning, System Alerts and Reports can now use this baseline.')
                if forecast_results_store.last_save_status().get('storage') == 'browser session only':
                    st.warning('The forecast is available across pages in this browser session, but local disk storage failed. It may be lost if the Streamlit session ends or the app restarts.')
        except Exception as exc:
            st.error(f'Forecast generated, but shared save failed: {type(exc).__name__}: {exc}')

        peak = float(pred.max())
        breaches = pred >= capacity
        warnings = pred >= capacity * 0.8
        energy_kwh = float(pred.sum() * 0.25)
        peak_time = pred.idxmax()
        excess_kw = max(0.0, peak - capacity)
        breach_hours = float(breaches.sum()) * 0.25
        warning_hours = float(warnings.sum()) * 0.25
        try:
            from forecast_ui import cards, panel
        except ImportError:
            def cards(items):
                for start in range(0, len(items), 3):
                    for col, (label, value) in zip(st.columns(3), items[start:start+3]):
                        col.metric(label, value)
            def panel(title, message, tone='blue'):
                st.markdown('**' + title + '**')
                (st.warning if tone in ('critical', 'warning') else st.info)(message)
        cards([('Highest expected electricity demand', f'{peak:.2f} kW'), ('Maximum electricity available', f'{capacity:.1f} kW'), ('Maximum predicted capacity exceedance' if excess_kw > 0 else 'Minimum spare grid capacity', f'{excess_kw:.2f} kW' if excess_kw > 0 else f'{capacity-peak:.2f} kW'), ('Total electricity expected to be used', f'{energy_kwh:,.1f} kWh'), ('Predicted breach duration', f'{breach_hours:g} hours'), ('Busiest predicted time', peak_time.strftime('%d %b %H:%M'))])

        st.caption('Exposure is cumulative across 15-minute prediction intervals, not necessarily continuous. Historical evaluation does not guarantee future accuracy.')
        # Presentation only: retain the original model outputs and saved forecast.
        from streamlit.components.v1 import html as _assessment_frame
        _status = ('Capacity exceeded' if peak > capacity else 'Capacity limit reached' if breaches.any() else 'Capacity warning predicted' if warnings.any() else 'Within configured capacity')
        _tone = '#991b1b' if breaches.any() else '#92400e' if warnings.any() else '#166534'
        _bg = '#fee2e2' if breaches.any() else '#fef3c7' if warnings.any() else '#dcfce7'
        _duration = lambda n: f'{int(n)//60} h {int(n)%60:02d} min'
        _items = [('Predicted peak', f'{peak:.2f} kW'), ('Grid capacity', f'{capacity:.2f} kW'), ('Warning threshold (80%)', f'{capacity*.8:.2f} kW'), ('Capacity shortfall' if peak > capacity else 'Remaining headroom', f'{abs(capacity-peak):.2f} kW'), ('Warning exposure', _duration(warning_hours*60)), ('Capacity exposure', _duration(breach_hours*60))]
        _tiles = ''.join(f'<div class="tile"><span>{label}</span><strong>{value}</strong></div>' for label,value in _items)
        _action = ('Review staggered charging, managed charging and the configured grid limit.' if breaches.any() else 'Monitor busy periods and consider staggered charging.' if warnings.any() else 'Continue monitoring demand and available headroom.')
        _detail = f'{100*breaches.mean():.1f}% of forecast intervals at or above capacity. Peak: {peak_time:%d %b %H:%M}.'
        _assessment_frame(f"""<style>body{{margin:0;font:16px Arial,sans-serif;color:#fff}} .outer{{background:#102a4c;border-radius:18px;padding:22px}} h2{{margin:0 0 8px;color:#94e5dd;font-size:24px}} .status{{background:{_bg};color:{_tone};padding:14px;border-radius:10px;margin:14px 0;line-height:1.5}} .grid{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}} .tile{{background:#214668;border-radius:12px;padding:15px}} .tile span{{color:#a3e4de;display:block;font-size:14px}} .tile strong{{display:block;color:white;font-size:25px;margin-top:8px}} p{{line-height:1.5;margin:12px 0 0}} small{{color:#d5e5f5}} @media(max-width:600px){{.grid{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}</style><div class="outer"><h2>Forecast Capacity Assessment</h2><small>{html.escape(str(name))} · {hours} hours</small><div class="status"><b>{_status}</b><br>{_detail}</div><div class="grid">{_tiles}</div><p><b style="color:#94e5dd">Recommended action:</b> {_action}</p><p><small>Exposure is cumulative. Forecasts are estimates, not measured overloads.</small></p></div>""", height=460, scrolling=True)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=pred.index, y=pred.values,
            name='LSTM 2 forecast' if method.startswith('Dedicated') else ('LSTM + historical-profile forecast' if hours > 72 else 'LSTM forecast'),
            mode='lines', line=dict(color='#087F8C', width=3, shape='linear'),
            hovertemplate='%{x|%d %b %Y %H:%M}<br>Prediction: %{y:.2f} kW<extra></extra>'))
        fig.add_trace(go.Scatter(
            x=[pred.index[0], pred.index[-1]], y=[capacity, capacity],
            name='Grid capacity', mode='lines', line=dict(color='#B91C1C', width=2.5, dash='dash'),
            hoverinfo='skip'))
        fig.add_trace(go.Scatter(
            x=[pred.index[0], pred.index[-1]], y=[capacity * 0.8, capacity * 0.8],
            name='80% capacity warning', mode='lines', line=dict(color='#92400E', width=2.5, dash='dot'),
            hoverinfo='skip'))
        # Highlight only actual predicted intervals above the configured limit.
        fig.add_trace(go.Bar(x=pred.index, y=(pred-capacity).clip(lower=0),
            base=capacity, width=15*60*1000, marker_color='rgba(220,38,38,0.16)',
            name='Predicted excess', hoverinfo='skip'))
        fig.add_trace(go.Scatter(x=[peak_time], y=[peak], mode='markers',
            marker=dict(color='#B91C1C',size=10), name='Predicted peak',
            hovertemplate='%{x|%d %b %H:%M}<br>Peak: %{y:.2f} kW<extra></extra>'))
        fig.update_layout(
            title=dict(text='Future demand prediction' if scenario else 'LSTM forecast after last observed interval',
                       font=dict(size=20, color='#0B1F3A')),
            height=520, font=dict(color='#111827', size=16),
            paper_bgcolor='#FFFFFF', plot_bgcolor='#F8FAFC',
            hovermode='x unified',
            xaxis=dict(tickfont=dict(color='#111827', size=15),
                       gridcolor='#CBD5E1', linecolor='#475569', showline=True,
                       title='Date and time', title_font=dict(color='#111827', size=16)),
            yaxis=dict(title='Demand (kW)', tickfont=dict(color='#111827', size=15),
                       gridcolor='#CBD5E1', linecolor='#475569', showline=True,
                       title_font=dict(color='#111827', size=16), rangemode='tozero'),
            legend=dict(orientation='h', y=1.13, x=0, font=dict(color='#111827', size=14),
                        bgcolor='rgba(255,255,255,0.95)'),
            margin=dict(l=55, r=30, b=60, t=105),
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption('Original 15-minute model predictions, joined by straight lines. No artificial demand spikes or smoothing added.')
        # Peak utilisation of the exact forecast shown above (no scenario uplift).
        st.markdown('#### Grid Capacity Utilisation')
        if np.isfinite(peak) and np.isfinite(capacity) and capacity > 0:
            _util = 100.0 * peak / capacity
            _warning_pct = 80.0  # Same warning threshold as the forecast chart above.
            _axis_max = max(125.0, _util * 1.15)
            _util_fig = go.Figure()
            for _lo, _hi, _fill in [(0, _warning_pct, 'rgba(15,159,143,0.08)'),
                                    (_warning_pct, 100, 'rgba(245,158,11,0.13)'),
                                    (100, _axis_max, 'rgba(220,38,38,0.08)')]:
                _util_fig.add_vrect(x0=_lo, x1=_hi, fillcolor=_fill, line_width=0, layer='below')
            _util_fig.add_trace(go.Bar(x=[_util], y=['Predicted peak demand'], orientation='h',
                marker_color='#2563EB', width=0.38, text=[f'{peak:.2f} kW · {_util:.1f}%'],
                textposition='outside', textfont=dict(color='#17365D', size=15), cliponaxis=False,
                customdata=[[peak]], hovertemplate='Predicted peak: %{customdata[0]:.2f} kW<br>Capacity used: %{x:.1f}%<extra></extra>', showlegend=False))
            _util_fig.add_vline(x=_warning_pct, line_dash='dash', line_color='#D97706', line_width=2,
                annotation_text='Warning (80%)', annotation_position='top left')
            _util_fig.add_vline(x=100, line_dash='dash', line_color='#DC2626', line_width=2,
                annotation_text='Grid capacity (100%)', annotation_position='top right')
            _util_fig.update_layout(template='plotly_white', height=255,
                paper_bgcolor='#F4F8FC', plot_bgcolor='#F4F8FC', font=dict(color='#17365D', size=14),
                margin=dict(l=20, r=125, t=50, b=55),
                xaxis=dict(title='Grid capacity used (%)', range=[0, _axis_max], ticksuffix='%', zeroline=False, gridcolor='#E2E8F0'),
                yaxis=dict(showgrid=False, automargin=True))
            st.plotly_chart(_util_fig, use_container_width=True, key=f'prediction_utilisation_{_slug(name)}')
            _headroom = capacity - peak
            st.caption(f'Predicted peak uses {_util:.1f}% of the {capacity:.2f} kW grid capacity. ' +
                       (f'Predicted capacity shortfall: {-_headroom:.2f} kW.' if _headroom < 0 else f'Remaining peak headroom: {_headroom:.2f} kW.') +
                       ' This is peak utilisation, not average utilisation or measured demand.')
        else:
            st.info('Grid capacity utilisation is unavailable for this forecast.')

        with st.expander('Compare with recent observed demand'):
            _recent = _regular(observations(name)).tail(96*7)
            if len(_recent):
                _observed_peak = float(_recent.max())
                st.caption(f'Latest {len(_recent)} available readings: observed peak {_observed_peak:.2f} kW. Forecast peak {peak:.2f} kW. Different periods; this is a plausibility check, not an accuracy test.')
                if peak > _observed_peak:
                    st.warning('The predicted peak is higher than the recent observed peak. Review the input data, model and forecast horizon before relying on this estimate.')
                _obs_fig = go.Figure(go.Scatter(x=_recent.index,y=_recent.values,mode='lines',line=dict(color='#475569',shape='linear'),name='Observed demand'))
                _obs_fig.update_layout(height=320,template='plotly_white',yaxis_title='Demand (kW)',xaxis_title='Recorded date and time',margin=dict(l=50,r=20,t=20,b=50))
                st.plotly_chart(_obs_fig,use_container_width=True)
        result_table = pd.DataFrame({
            'timestamp': pred.index, 'predicted_demand_kw': pred.values,
            'prediction_type': ['LSTM_2_direct' if method.startswith('Dedicated') else ('LSTM_1' if i < 72 * 4 else 'historical_profile') for i in range(len(pred))],
            'grid_capacity_kw': capacity,
            'grid_headroom_kw': capacity - pred.values,
            'capacity_exceeded': pred.values >= capacity,
        })
        st.download_button('Download forecast CSV', result_table.to_csv(index=False),
                           file_name=f'{_slug(name)}_forecast.csv', mime='text/csv',
                           key=f'download_forecast_{_slug(name)}')
        if scenario:
            st.caption('Future-date forecasts use historical-pattern inputs and have not been validated against actual demand on the selected date.')
        else:
            st.caption('Forecasts start after the latest available reading; live telemetry is not automatically received.')
    except Exception as exc:
        st.error(f'Forecast generated, but results could not be displayed: {exc}')

