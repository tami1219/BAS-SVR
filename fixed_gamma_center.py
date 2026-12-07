from pathlib import Path
import sys,time,json
import numpy as np
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R))
import silicon_fair_experiment as e
O=Path(__file__).resolve().parent
lower=e.LOWER[[0,2]];upper=e.UPPER[[0,2]]
center=(lower+upper)/2
def unpack(p):return np.array([p[0],np.log10(e.GAMMA_FIXED),p[1]])
records=[]
for seed in range(10):
    rng=np.random.default_rng(seed)
    current=center.copy();calls=1
    best=current.copy();bl=e.cv_svr(unpack(best));history=[(1,bl)]
    start=time.perf_counter()
    for k in range(1,81):
        direction=rng.normal(size=2);direction/=np.linalg.norm(direction)
        dis=max(.03,.8*.96**(k-1));step=max(.015,.7*.97**(k-1))
        l=np.clip(current-dis*direction/2,lower,upper)
        r=np.clip(current+dis*direction/2,lower,upper)
        ll,rr=e.cv_svr(unpack(l)),e.cv_svr(unpack(r));calls+=2
        if ll<bl:best,bl=l.copy(),ll
        if rr<bl:best,bl=r.copy(),rr
        current=np.clip(current+step*np.sign(ll-rr)*direction,lower,upper)
        history.append((calls,bl))
    p=e.forecast_svr(unpack(best))
    rec={'seed':seed,'CV_RMSE':bl,'R2':e.metrics(e.YV,p)['R2'],'params':(10**unpack(best)).tolist(),'history':history,'seconds':time.perf_counter()-start}
    records.append(rec)
    (O/'fixed_gamma_center_runs.json').write_text(json.dumps(records,indent=2),encoding='utf8')
    print(seed,round(bl,6),round(rec['R2'],5),flush=True)
print('DONE',flush=True)
