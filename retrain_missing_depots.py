"""Train missing Optivolt short-term models; preserve existing artifacts in backups."""
import argparse, json, shutil, tempfile
from pathlib import Path
from datetime import datetime
import numpy as np
import keras
from train_augmented_lstms_repaired import read_real, short_windows, metrics
ROOT = Path(__file__).resolve().parent
DEPOTS = ('Premier Park', 'Victoria', 'Whitechapel')

def train(depot, epochs):
    slug = depot.lower().replace(' ', '_')
    days, dates, observed = read_real(ROOT / f"UKPN_OptimisePrime_{depot.replace(' ', '_')}.csv")
    x, y, ends = short_windows(days)
    _, flags, _ = short_windows(observed)
    a, b = int(len(days)*.7)*96, int(len(days)*.85)*96
    masks = [(ends<a)&flags, (ends>=a)&(ends<b)&flags, (ends>=b)&flags]
    if min(m.sum() for m in masks)<10: raise ValueError('Insufficient observed targets')
    tr, va, te = masks
    mean, std = float(days.reshape(-1)[:a].mean()), max(float(days.reshape(-1)[:a].std()), 1e-6)
    xs = ((x-mean)/std)[...,None].astype('float32')
    ys = ((y-mean)/std).astype('float32').reshape(-1,1)
    keras.backend.clear_session(); keras.utils.set_random_seed(42)
    model = keras.Sequential([keras.layers.Input((96,1)), keras.layers.LSTM(48), keras.layers.Dense(24, activation='relu'), keras.layers.Dense(1)])
    model.compile(optimizer=keras.optimizers.Adam(.001), loss='mse')
    print(f'{depot}: train/validation/test = {[int(m.sum()) for m in masks]}', flush=True)
    model.fit(xs[tr],ys[tr],validation_data=(xs[va],ys[va]),epochs=epochs,batch_size=64,verbose=2,shuffle=False,callbacks=[keras.callbacks.EarlyStopping(patience=5,restore_best_weights=True)])
    pred = np.maximum(0,model.predict(xs[te],verbose=0).reshape(-1)*std+mean)
    result = metrics(y[te],pred)
    result.update(depot=depot, model_kind='short', training_source='historical CSV only', evaluation='one-step observed holdout', real_test_start=str(dates[b//96]))
    models=ROOT/'models'; models.mkdir(exist_ok=True)
    names=[f'{slug}.keras',f'{slug}_scalers.npz',f'{slug}_metadata.json']
    with tempfile.TemporaryDirectory(dir=models) as tmp:
        stage=Path(tmp)
        model.save(stage/names[0]); np.savez_compressed(stage/names[1],x_mean=[mean],x_scale=[std],y_mean=[mean],y_scale=[std]); (stage/names[2]).write_text(json.dumps(result,indent=2),encoding='utf-8')
        loaded=keras.models.load_model(stage/names[0],compile=False)
        if not np.isfinite(loaded(xs[te][:1],training=False).numpy()).all(): raise ValueError('Reload prediction failed')
        backup=models/'retraining_backups'/f'{slug}_{datetime.now():%Y%m%d_%H%M%S_%f}'; backup.mkdir(parents=True)
        for name in names:
            if (models/name).exists(): shutil.copy2(models/name,backup/name)
        try:
            for name in names: (stage/name).replace(models/name)
        except Exception:
            for name in names:
                if (backup/name).exists(): shutil.copy2(backup/name,models/name)
                elif (models/name).exists(): (models/name).unlink()
            raise
    print(json.dumps(result,indent=2)); print(f'SAVED {depot}; backup: {backup}',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--depot',choices=DEPOTS+('all',),default='all'); p.add_argument('--epochs',type=int,default=35); args=p.parse_args()
    for depot in DEPOTS if args.depot=='all' else (args.depot,): train(depot,args.epochs)
