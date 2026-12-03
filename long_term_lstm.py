"""Inference for a separately trained, direct multi-output 30-day LSTM."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def version_folder(depot, version=None):
    import depot_updates as du
    version = version or du.registry().get(depot, {}).get('active_long', 'original')
    if version == 'original':
        return ROOT / 'models' / 'long_term_lstm' / depot.replace(' ', '_').lower() if depot in du.BUILTIN else None
    if not __import__('re').fullmatch(r'v[0-9]+', version):
        return None
    return du.depot_dir(depot) / 'long_versions' / version


def model_available(depot):
    folder = version_folder(depot)
    return folder is not None and (folder / 'model.keras').is_file() and (folder / 'metadata.json').is_file()


def revision(depot):
    folder = version_folder(depot)
    return str(folder) if model_available(depot) else 'unavailable'

def active_version(depot):
    import depot_updates as du
    return du.registry().get(depot, {}).get('active_long', 'original')

def artifact_revision(depot):
    folder = version_folder(depot)
    if not model_available(depot): return ('unavailable',)
    return (str(folder), (folder/'model.keras').stat().st_mtime_ns, (folder/'metadata.json').stat().st_mtime_ns)

def evaluation_versions(depot):
    import depot_updates as du
    result = []
    for p in sorted((du.depot_dir(depot)/'long_versions').glob('v*')):
        try:
            m = json.loads((p/'metadata.json').read_text())
            if m.get('depot') == depot and m.get('version') == p.name and m.get('candidate_metrics') and (p/'model.keras').is_file(): result.append(p.name)
        except (OSError, ValueError): pass
    return result


def prepare(series):
    series = pd.Series(series).sort_index().resample('15min').mean()
    counts = series.resample('D').count()
    dates = counts[counts == 96].index
    groups = dates.to_series().diff().dt.days.ne(1).cumsum()
    blocks = [g.index for _, g in dates.to_series().groupby(groups)]
    block = max(blocks, key=len) if blocks else dates
    n = len(block)
    cut, val = int(n*.70), int(n*.85)
    starts = np.arange(60, max(60,n-29))
    masks = (starts+30 <= cut, (starts >= cut)&(starts+30 <= val), starts >= val)
    counts = tuple(int(m.sum()) for m in masks)
    if n:
        days = series.loc[block[0]:block[-1]+pd.Timedelta(hours=23,minutes=45)].to_numpy(np.float32).reshape(-1,96)
    else:
        days = np.empty((0,96),np.float32)
    return days, block, starts, masks, counts


def train(depot, series, capacity, epochs, progress):
    import tensorflow as tf
    import depot_updates as du
    import time
    days, dates, starts, masks, counts = prepare(series)
    if min(counts) < 10:
        raise ValueError('Need at least 10 complete 30-day target windows in each chronological partition.')
    cut = int(len(days)*.70)
    mean, std = float(days[:cut].mean()), max(float(days[:cut].std()),1e-6)
    x = np.asarray([days[i-60:i] for i in starts],np.float32)
    y = np.asarray([days[i:i+30].reshape(-1) for i in starts],np.float32)
    x = (x-mean)/std
    tr, va, te = masks
    model = tf.keras.Sequential([tf.keras.layers.Input((60,96)),tf.keras.layers.LSTM(48),tf.keras.layers.Dense(256,activation='relu'),tf.keras.layers.Dropout(.2),tf.keras.layers.Dense(2880)])
    model.compile(optimizer=tf.keras.optimizers.Adam(.001),loss='mse')
    class Progress(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            progress.progress(.1+.7*(epoch+1)/epochs,text=f'LSTM 2 epoch {epoch+1}/{epochs} · validation loss {(logs or {}).get("val_loss",0):.4f}')
    started=time.perf_counter()
    model.fit(x[tr],(y[tr]-mean)/std,validation_data=(x[va],(y[va]-mean)/std),epochs=epochs,batch_size=16,shuffle=False,verbose=0,callbacks=[Progress(),tf.keras.callbacks.EarlyStopping(patience=7,restore_best_weights=True)])
    duration=time.perf_counter()-started
    actual=y[te].ravel(); pred=np.maximum(0,model.predict(x[te],verbose=0)*std+mean).ravel()
    baseline=(x[te,-30:]*std+mean).ravel()
    scores=du._scores(actual,pred,capacity); scores['Training duration (s)']=round(duration,2)
    scores['Peak-demand MAE (kW)']=float(np.mean(np.abs(actual[actual>=capacity]-pred[actual>=capacity]))) if np.any(actual>=capacity) else None
    root=du.depot_dir(depot)/'long_versions'; root.mkdir(parents=True,exist_ok=True)
    version='v'+str(max([int(p.name[1:]) for p in root.iterdir() if p.name.startswith('v') and p.name[1:].isdigit()],default=0)+1)
    folder=root/version; folder.mkdir()
    model.save(folder/'model.keras')
    meta=dict(depot=depot,version=version,mean=mean,std=std,input_days=60,output_days=30,steps_per_day=96,train_windows=counts[0],validation_windows=counts[1],test_windows=counts[2],candidate_metrics=scores,baseline_metrics={**du._scores(actual,baseline,capacity), 'Peak-demand MAE (kW)':float(np.mean(np.abs(actual[actual>=capacity]-baseline[actual>=capacity]))) if np.any(actual>=capacity) else None},capacity_kw=float(capacity),last_observation=str(dates[-1]),evaluation='Non-crossing chronological target partitions; overlapping windows count forecast instances.')
    (folder/'metadata.json').write_text(json.dumps(meta,indent=2))
    progress.progress(1.,text='LSTM 2 candidate saved; activation required')
    return meta


def render_versions(depot):
    import streamlit as st
    import depot_updates as du
    root=du.depot_dir(depot)/'long_versions'
    versions=[]
    original=version_folder(depot,'original')
    if original and (original/'model.keras').is_file() and (original/'metadata.json').is_file(): versions.append('original')
    for p in sorted(root.glob('v*')):
        try:
            m=json.loads((p/'metadata.json').read_text())
            if m['depot']==depot and m['version']==p.name and (p/'model.keras').is_file(): versions.append(p.name)
        except (OSError,ValueError,KeyError): pass
    from html import escape
    active=du.registry().get(depot,{}).get('active_long','original')
    status=escape(active) if active in versions else 'Not activated / files unavailable'
    st.markdown(f"""<div style="background:#102b4e;border-radius:18px;padding:22px;color:#ffffff;margin:12px 0;border-top:3px solid #35c3c5">
    <div style="font-size:23px;font-weight:750;color:#a5e9e6">LSTM 2 — Long-term model version control</div>
    <div style="margin-top:10px;color:#ffffff">Selected depot: <b>{escape(str(depot))}</b></div>
    <div style="margin-top:12px;background:#204466;padding:14px;border-radius:12px"><span style="color:#b8e5ec">Active LSTM 2</span><div style="font-size:21px;font-weight:700;color:#ffffff">{status}</div></div></div>""",unsafe_allow_html=True)
    if not versions:
        st.info('No saved long-term model. Train an LSTM 2 candidate before activation.')
        return
    choice=st.selectbox('Choose LSTM 2 version',versions,index=versions.index(active) if active in versions else 0,key='long_version_'+du._slug(depot))
    if st.button('Activate selected LSTM 2',key='long_activate_'+du._slug(depot),type='primary',disabled=choice==active):
        d=du.registry(); d.setdefault(depot,{})['active_long']=choice; du._save_registry(d); st.rerun()
    meta=json.loads((version_folder(depot,choice)/'metadata.json').read_text())
    if 'candidate_metrics' in meta:
        c=meta['candidate_metrics']; base=meta.get('baseline_metrics',{})
        def fmt(v):
            try:
                return f'{float(v):.3f}' if np.isfinite(float(v)) else 'N/A'
            except (TypeError,ValueError): return 'N/A'
        tiles=''.join(f'<div style="background:#204466;border-radius:12px;padding:15px;flex:1;min-width:125px"><div style="color:#b8e5ec">{escape(k)}</div><div style="font-size:25px;font-weight:700;color:#fff">{fmt(c.get(k))}</div></div>' for k in ('MAE (kW)','RMSE (kW)','R²','Breach recall (%)'))
        keys=list(dict.fromkeys([*c,*base]))
        rows=''.join(f'<tr><td style="padding:10px;border-bottom:1px solid #365777;color:#e0edf8">{escape(k)}</td><td style="padding:10px;border-bottom:1px solid #365777;color:#fff;font-weight:700">{fmt(c.get(k))}</td><td style="padding:10px;border-bottom:1px solid #365777;color:#e0edf8">{fmt(base.get(k))}</td></tr>' for k in keys)
        st.markdown(f"""<div style="background:#102b4e;border-radius:18px;padding:22px;color:#fff;margin-top:16px">
        <div style="font-size:23px;font-weight:750;color:#a5e9e6">Long-term model evaluation</div>
        <div style="color:#e0edf8;margin:8px 0 16px">Selected version: {escape(choice)} · Held-out forecast evaluation</div>
        <div style="display:flex;flex-wrap:wrap;gap:12px">{tiles}</div>
        <div style="font-size:18px;font-weight:700;color:#a5e9e6;margin:20px 0 10px">Comparison with 30-day persistence</div>
        <table style="width:100%;border-collapse:collapse;background:#173758;color:#fff;text-align:left"><thead><tr><th style="padding:10px;color:#a5e9e6">Evaluation criterion</th><th style="padding:10px;color:#a5e9e6">LSTM 2</th><th style="padding:10px;color:#a5e9e6">Persistence</th></tr></thead><tbody>{rows}</tbody></table>
        <div style="color:#d5e5f4;margin-top:14px;font-size:14px">N/A means the metric is undefined or not recorded. Evaluation results do not guarantee future accuracy.</div></div>""",unsafe_allow_html=True)


def forecast(depot, history, hours):
    """Predict 15-minute values from the most recent 60 complete days.

    Forecasts are anchored to the last observation; future-date scenarios are
    intentionally unsupported because the trained model has no future covariates.
    """
    import tensorflow as tf
    if not 1 <= int(hours) <= 720:
        raise ValueError('Horizon must be between 1 and 720 hours.')
    folder = version_folder(depot)
    if not model_available(depot):
        raise FileNotFoundError(f'No trained 30-day LSTM for {depot}. Run train_long_term_lstm.py first.')
    meta = json.loads((folder / 'metadata.json').read_text())
    series = pd.Series(history).sort_index().resample('15min').mean().dropna()
    # Input must be aligned to a complete 60-day block ending at 23:45.
    if series.index[-1].hour != 23 or series.index[-1].minute != 45:
        raise ValueError('30-day LSTM requires the latest reading at 23:45 (complete day).')
    tail = series.tail(60 * 96)
    expected = pd.date_range(series.index[-1] - pd.Timedelta(minutes=15 * (60 * 96 - 1)),
                             periods=60 * 96, freq='15min')
    if len(tail) != len(expected) or not tail.index.equals(expected):
        raise ValueError('30-day LSTM requires 60 consecutive complete days of readings.')
    x = ((tail.to_numpy(dtype='float32').reshape(1, 60, 96) - meta['mean']) / meta['std'])
    model = tf.keras.models.load_model(folder / 'model.keras', compile=False)
    result = np.maximum(0, model.predict(x, verbose=0).reshape(-1) * meta['std'] + meta['mean'])
    n = int(hours) * 4
    dates = pd.date_range(series.index[-1] + pd.Timedelta(minutes=15), periods=n, freq='15min')
    return tail, pd.Series(result[:n], index=dates, name='Dedicated 30-day LSTM (kW)')
