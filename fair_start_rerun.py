# Input: BAS-SVR硅含量数据.xlsx in the same directory. Run: python fair_start_rerun.py
from __future__ import annotations
import hashlib, json, platform, sys, time, os
from pathlib import Path
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import silicon_fair_experiment as exp
OUT=ROOT
OUT.mkdir(exist_ok=True)
assert hashlib.sha256(exp.DATA.read_bytes()).hexdigest()=='4013f749015ccac011746303a6a039f60550a4e3682d9f6d560b295a629a6b27'
center=(exp.LOWER+exp.UPPER)/2
baseline=exp.cv_svr(center)
assert exp.BUDGET==161 and len(exp.FOLDS)==5
def bas_center(seed):
    rng=np.random.default_rng(seed)
    current=center.copy()
    calls=1;best=current.copy();best_loss=exp.cv_svr(best)
    history=[(calls,best_loss)]
    for k in range(1,81):
        direction=rng.normal(size=len(current));direction/=np.linalg.norm(direction)
        distance=max(.03,.8*.96**(k-1));step=max(.015,.7*.97**(k-1))
        left=np.clip(current-distance*direction/2,exp.LOWER,exp.UPPER)
        right=np.clip(current+distance*direction/2,exp.LOWER,exp.UPPER)
        ll,rl=exp.cv_svr(left),exp.cv_svr(right);calls+=2
        if ll<best_loss:best,best_loss=left.copy(),ll
        if rl<best_loss:best,best_loss=right.copy(),rl
        current=np.clip(current+step*np.sign(ll-rl)*direction,exp.LOWER,exp.UPPER)
        history.append((calls,best_loss))
    assert calls==161
    return best,best_loss,history
methods={'BAS':bas_center,'PSO':exp.search_pso,'Random':exp.search_random}
records=[]
env={'python':platform.python_version(),'platform':platform.platform(),
     'cpu':(next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),platform.processor()) if Path('/proc/cpuinfo').exists() else (platform.processor() or os.environ.get('PROCESSOR_IDENTIFIER','unknown'))),
     'numpy':np.__version__,'sklearn':exp.sklearn.__version__,'scipy':exp.scipy.__version__,
     'input_sha256':hashlib.sha256(exp.DATA.read_bytes()).hexdigest(),
     'initial_log10_C_gamma_epsilon':center.tolist(),'initial_cv_rmse':baseline,
     'train_heats':'1-800','test_heats':'801-1000','n_folds':5,'budget_per_seed':161,'seeds':list(range(10))}
(OUT/'protocol.json').write_text(json.dumps(env,ensure_ascii=False,indent=2),encoding='utf8')
for seed in range(10):
    order=['BAS','PSO','Random']
    order=order[seed%3:]+order[:seed%3]
    for name in order:
        start=time.perf_counter()
        params,cv,history=methods[name](seed)
        search_seconds=time.perf_counter()-start
        fitted=exp.svr(params).fit(exp.XT,exp.YT)
        pred=fitted.predict(exp.XV)
        elapsed=time.perf_counter()-start
        record={'name':name,'seed':seed,'CV_RMSE':float(cv),'R2':float(r2_score(exp.YV,pred)),
                'RMSE':float(np.sqrt(mean_squared_error(exp.YV,pred))),
                'params_log10':params.tolist(),'params_C_gamma_epsilon':(10**params).tolist(),
                'history':history,'evaluations':history[-1][0],
                'search_seconds':search_seconds,'search_and_fit_seconds':elapsed}
        records.append(record)
        (OUT/'runs.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf8')
        print(f"{name} seed={seed} CV={cv:.6f} R2={record['R2']:.5f} time={elapsed:.2f}s",flush=True)
print('DONE',len(records),flush=True)
