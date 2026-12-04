import json, numpy as np, itertools
src=open('sim.py').read().split('grid = list')[0]
exec(src)
rng2=np.random.default_rng(7)
# Randomly perturb key parameters by editing globals via wrapper: tolerance, uncertainty weight, comfort
res=[]
for i in range(40):
    tau=rng2.uniform(1.5,5); wU=rng2.uniform(0.6,2.5); com=rng2.uniform(0,1.2)
    curve=[(c,run(c,weeks=104,n=120,tau=tau,wU_init=wU,comfort=com)) for c in range(0,21)]
    short=[(c,run(c,weeks=4,n=120,tau=tau,wU_init=wU,comfort=com)) for c in range(0,21)]
    jo=max(curve,key=lambda x:x[1]['joint'])[0]
    interior = 0<jo<20
    s_init=max(short,key=lambda x:x[1]['init'])[0]; l_init=max(curve,key=lambda x:x[1]['init'])[0]
    res.append(dict(tau=tau,wU=wU,com=com,joint=jo,interior=interior,short_init=s_init,long_init=l_init))
J=[r['joint'] for r in res]
print('interior share',np.mean([r['interior'] for r in res]))
print('joint opt range',min(J),max(J),'median',np.median(J))
print('short>long share',np.mean([r['short_init']>r['long_init'] for r in res]))
print('corr tau-joint',np.corrcoef([r['tau'] for r in res],J)[0,1])
json.dump(res,open('robust.json','w'))
