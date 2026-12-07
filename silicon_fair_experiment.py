"""Training-only fair-budget experiment on the supplied 1000-heat series.

All forecasts are one step ahead, conditional on observed preceding heats.
No supplied normalized values or test targets are used for selection.
"""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import norm
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVR

from bas_svr_recheck import load_series, windowed

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'BAS-SVR硅含量数据.xlsx'
OUT = ROOT / 'silicon_fair_results'
OUT.mkdir(exist_ok=True)
RAW = load_series(DATA)
assert len(RAW) == 1000
X, Y, HEAT = windowed(RAW, 8)
TRAIN, TEST = HEAT < 800, HEAT >= 800
XT, YT, XV, YV = X[TRAIN], Y[TRAIN], X[TEST], Y[TEST]
assert len(YT) == 792 and len(YV) == 200
FOLDS = list(TimeSeriesSplit(n_splits=5).split(XT))
LOWER = np.array([-2., -3., -3.])
UPPER = np.array([3., 2., -.3])
GAMMA_FIXED = .471
SEEDS = list(range(10))
BUDGET = 161


def svr(params):
    return make_pipeline(MinMaxScaler(), SVR(C=10**params[0], gamma=10**params[1],
                                            epsilon=10**params[2], kernel='rbf'))


def cv_model(factory):
    errors=[]
    for tr, va in FOLDS:
        fitted=factory().fit(XT[tr],YT[tr])
        errors.extend((YT[va]-fitted.predict(XT[va]))**2)
    return float(np.sqrt(np.mean(errors)))


def cv_svr(params):
    return cv_model(lambda:svr(params))


def forecast_svr(params):
    return svr(params).fit(XT,YT).predict(XV)


def search_bas(seed, reduced=False):
    rng=np.random.default_rng(seed)
    lower,upper=(LOWER[[0,2]],UPPER[[0,2]]) if reduced else (LOWER,UPPER)
    def unpack(p):
        return np.array([p[0],np.log10(GAMMA_FIXED),p[1]]) if reduced else p
    current=rng.uniform(lower,upper)
    calls=1; best=current.copy(); best_loss=cv_svr(unpack(best))
    history=[(calls,best_loss)]
    for k in range(1,81):
        direction=rng.normal(size=len(current)); direction/=np.linalg.norm(direction)
        distance=max(.03,.8*.96**(k-1)); step=max(.015,.7*.97**(k-1))
        left=np.clip(current-distance*direction/2,lower,upper)
        right=np.clip(current+distance*direction/2,lower,upper)
        left_loss,right_loss=cv_svr(unpack(left)),cv_svr(unpack(right))
        calls+=2
        if left_loss<best_loss: best,best_loss=left.copy(),left_loss
        if right_loss<best_loss: best,best_loss=right.copy(),right_loss
        current=np.clip(current+step*np.sign(left_loss-right_loss)*direction,lower,upper)
        history.append((calls,best_loss))
    assert calls==BUDGET
    return unpack(best),best_loss,history


def search_pso(seed):
    rng=np.random.default_rng(seed)
    center=(LOWER+UPPER)/2
    best=center.copy(); best_loss=cv_svr(best); calls=1
    position=rng.uniform(LOWER,UPPER,size=(8,3))
    velocity=np.zeros_like(position)
    personal=position.copy(); personal_loss=np.full(8,np.inf)
    history=[(calls,best_loss)]
    for iteration in range(20):
        for j in range(8):
            loss=cv_svr(position[j]); calls+=1
            if loss<personal_loss[j]:personal[j],personal_loss[j]=position[j].copy(),loss
            if loss<best_loss:best,best_loss=position[j].copy(),loss
        history.append((calls,best_loss))
        velocity=.7*velocity+1.4*rng.random((8,3))*(personal-position)+1.4*rng.random((8,3))*(best-position)
        position=np.clip(position+velocity,LOWER,UPPER)
    assert calls==BUDGET
    return best,best_loss,history


def search_random(seed):
    rng=np.random.default_rng(seed)
    center=(LOWER+UPPER)/2
    best=center.copy(); best_loss=cv_svr(best)
    history=[(1,best_loss)]
    for calls in range(2,BUDGET+1):
        candidate=rng.uniform(LOWER,UPPER)
        loss=cv_svr(candidate)
        if loss<best_loss:best,best_loss=candidate.copy(),loss
        history.append((calls,best_loss))
    return best,best_loss,history


def metrics(y,p):
    e=p-y
    return {'n':len(y),'RMSE':float(np.sqrt(np.mean(e*e))),
            'MAE':float(mean_absolute_error(y,p)),
            'MAPE_percent':float(np.mean(np.abs(e/y))*100),
            'R2':float(r2_score(y,p))}


def fit_ar(y, p, d):
    target=np.diff(y) if d else y
    start=p
    feature=np.array([[1., *target[i-p:i][::-1]] for i in range(start,len(target))])
    coef=np.linalg.lstsq(feature,target[start:],rcond=None)[0]
    return coef


def predict_ar(raw, indices, p, d, coef):
    out=[]
    for t in indices:
        hist=np.diff(raw[:t]) if d else raw[:t]
        feature=np.array([1.,*hist[-p:][::-1]]) if p else np.array([1.])
        delta=float(feature@coef)
        out.append(float(raw[t-1]+delta if d else delta))
    return np.array(out)


def run_arima():
    records=[]
    # ARIMA(p,d,0), p=0..8, d=0/1, conditional least squares.
    for d in (0,1):
        for p in range(9):
            errors=[]
            for tr,va in FOLDS:
                train_end=int(HEAT[TRAIN][tr[-1]])+1
                coef=fit_ar(RAW[:train_end],p,d)
                pred=predict_ar(RAW,HEAT[TRAIN][va],p,d,coef)
                errors.extend((YT[va]-pred)**2)
            records.append({'p':p,'d':d,'q':0,'CV_RMSE':float(np.sqrt(np.mean(errors)))})
    best=min(records,key=lambda x:x['CV_RMSE'])
    coef=fit_ar(RAW[:800],best['p'],best['d'])
    return best,records,predict_ar(RAW,HEAT[TEST],best['p'],best['d'],coef)


def run_boosting():
    candidates=[]
    for leaves in (7,15):
        for rate in (.05,.1):
            for rounds in (120,240):
                params={'max_leaf_nodes':leaves,'learning_rate':rate,'max_iter':rounds}
                cv=cv_model(lambda p=params:HistGradientBoostingRegressor(**p,l2_regularization=1.,
                                    min_samples_leaf=10,random_state=0,early_stopping=False))
                candidates.append({'params':params,'CV_RMSE':cv})
    best=min(candidates,key=lambda x:x['CV_RMSE'])
    fitted=HistGradientBoostingRegressor(**best['params'],l2_regularization=1.,
                                min_samples_leaf=10,random_state=0,early_stopping=False).fit(XT,YT)
    return best,candidates,fitted.predict(XV)


def dm(a,b,hac_lags=7):
    # Positive loss difference indicates that model a is worse than b.
    diff=(YV-a)**2-(YV-b)**2
    mean=float(diff.mean()); centered=diff-mean; n=len(diff)
    s=float(np.dot(centered,centered)/n)
    for k in range(1,hac_lags+1):
        s+=2*(1-k/(hac_lags+1))*float(np.dot(centered[k:],centered[:-k])/n)
    z=mean/np.sqrt(max(s,1e-25)/n)
    return {'mean_sq_loss_difference':mean,'HAC_lags':hac_lags,
            'z':float(z),'p_two_sided':float(2*norm.sf(abs(z)))}


def block_ci(a,b,seed=20261204,draws=3000,block=8):
    rng=np.random.default_rng(seed)
    deltas=[]; n=len(YV)
    for _ in range(draws):
        starts=rng.integers(0,n-block+1,size=(n+block-1)//block)
        idx=np.concatenate([np.arange(s,s+block) for s in starts])[:n]
        ea=YV[idx]-a[idx]; eb=YV[idx]-b[idx]
        deltas.append(np.sqrt(np.mean(ea*ea))-np.sqrt(np.mean(eb*eb)))
    return np.quantile(deltas,[.025,.975]).tolist()


def main():
    predictions={'Persistence':RAW[799:999],
                 'Default-SVR':make_pipeline(MinMaxScaler(),SVR(kernel='rbf')).fit(XT,YT).predict(XV),
                 # Historical raw-output key: these parameters were selected by
                 # BAS in the original paper; this is not an untuned SVR baseline.
                 'Fixed-SVR':forecast_svr(np.log10([18.75,.471,.035]))}
    ar_best,ar_candidates,predictions['ARIMA']=run_arima()
    gb_best,gb_candidates,predictions['GradientBoosting']=run_boosting()
    print('Fitted deterministic baselines',flush=True)
    searches={}
    for name,method in [('BAS-SVR',lambda seed:search_bas(seed)),
                        ('PSO-SVR',search_pso),('Random-SVR',search_random),
                        ('BAS-fixed-gamma',lambda seed:search_bas(seed,reduced=True))]:
        results=[]
        for seed in SEEDS:
            started=time.perf_counter()
            params,cv,history=method(seed)
            test=forecast_svr(params)
            results.append({'seed':seed,'CV_RMSE':cv,'params_C_gamma_epsilon':(10**params).tolist(),
                            'evaluations':BUDGET,'wall_seconds':time.perf_counter()-started,
                            'test_metrics':metrics(YV,test),'history':history})
            # Keep predictions separately for analysis and preserve a checkpoint per method.
            np.save(OUT/f'{name}_seed{seed}_test.npy',test)
            print(f'{name} seed={seed} CV={cv:.5f} test_R2={r2_score(YV,test):.4f}',flush=True)
        selected=min(results,key=lambda r:r['CV_RMSE'])
        predictions[name]=np.load(OUT/f"{name}_seed{selected['seed']}_test.npy")
        searches[name]={'runs':results,'selected_seed':selected['seed'],
                        'mean_test_R2':float(np.mean([r['test_metrics']['R2'] for r in results])),
                        'sd_test_R2':float(np.std([r['test_metrics']['R2'] for r in results],ddof=1)),
                        'mean_test_RMSE':float(np.mean([r['test_metrics']['RMSE'] for r in results])),
                        'sd_test_RMSE':float(np.std([r['test_metrics']['RMSE'] for r in results],ddof=1))}
        (OUT/f'{name}_search.json').write_text(json.dumps(searches[name],ensure_ascii=False,indent=2),encoding='utf-8')
    tested=['Fixed-SVR','Default-SVR','Persistence','ARIMA','GradientBoosting','PSO-SVR','Random-SVR','BAS-fixed-gamma']
    comparisons={name:{'DM':dm(predictions['BAS-SVR'],predictions[name]),
                       'block_bootstrap_95pct_CI_delta_RMSE':block_ci(predictions['BAS-SVR'],predictions[name])}
                 for name in tested}
    # Holm family-wise correction over the eight predeclared BAS comparisons.
    ordered=sorted(tested,key=lambda name:comparisons[name]['DM']['p_two_sided'])
    adjusted=0.
    for rank,name in enumerate(ordered):
        adjusted=max(adjusted,(len(tested)-rank)*comparisons[name]['DM']['p_two_sided'])
        comparisons[name]['DM']['Holm_p']=min(1.,adjusted)
    output={'protocol':{'data':DATA.name,'sha256':hashlib.sha256(DATA.read_bytes()).hexdigest(),
                        'train_heats':'1-800','test_heats':'801-1000','lag':8,'window_train_count':792,
                        'folds':5,'test_one_step_uses_observed_past':True,
                        'precomputed_full_series_normalization_used':False,
                        'anomaly_replacement':False,'optimizer_budget_per_seed':BUDGET,
                        'optimizer_seeds':SEEDS,'arima_fit':'conditional least squares, q=0',
                        'python':platform.python_version(),'sklearn':sklearn.__version__,
                        'numpy':np.__version__,'scipy':scipy.__version__},
            'model_metrics':{k:metrics(YV,v) for k,v in predictions.items()},
            'arima_best':ar_best,'arima_candidates':ar_candidates,
            'boosting_best':gb_best,'boosting_candidates':gb_candidates,
            'searches':searches,'BAS_pairwise_comparisons':comparisons}
    (OUT/'results.json').write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8')
    with (OUT/'test_predictions.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream); writer.writerow(['heat','y_true',*predictions])
        for i in range(200):writer.writerow([i+801,YV[i],*(p[i] for p in predictions.values())])
    print('RESULTS='+str((OUT/'results.json').resolve()),flush=True)


if __name__=='__main__':main()
