import pandas as pd, numpy as np
D='/kaggle/input/competitions/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027/'
ct=pd.read_csv(D+'combine_tracking.csv')
w=ct[ct.drill_type=='SKILL_DRILLS_WR'].copy()
w['t']=pd.to_datetime(w.time)
pid=w[w.entity_type=='PLAYER'].nfl_id.value_counts().index[5]
for dn in ['SLANT_ROUTE_LEFT','CURL_ROUTE_RIGHT','COMEBACK_ROUTE_RIGHT','SPEED_OUT_ROUTE_LEFT','DAGGER_ROUTE_LEFT','POST_CORNER_ROUTE_RIGHT']:
    e=w[(w.nfl_id==pid)&(w.drill_name==dn)]
    if e.empty: continue
    ev=e.event_id.iloc[0]; p=e[(e.event_id==ev)&(e.entity_type=='PLAYER')].sort_values('t'); b=e[(e.event_id==ev)&(e.entity_type=='BALL')].sort_values('t')
    h=np.degrees(np.arctan2(np.diff(p.y.values),np.diff(p.x.values)))
    print(dn,'frames',len(p),'ballframes',len(b),'att',e.attempt.unique()[:4])
    print(' s  ',' '.join(f'{v:.1f}' for v in p.s.values[::2]))
    print(' a  ',' '.join(f'{v:.1f}' for v in p.a.values[::2]))
    print(' dir',' '.join(f'{v:.0f}' for v in p.dir.values[::2]))
    print(' hxy',' '.join(f'{v:.0f}' for v in h[::2]))
    if len(b): print(' ball first t idx',int(((b.t.iloc[0]-p.t.iloc[0]).total_seconds())*10),'ball s',' '.join(f'{v:.0f}' for v in b.s.values[::3]))
# event length dist per drill
L=w[w.entity_type=='PLAYER'].groupby(['drill_name','event_id']).size().groupby('drill_name').median()
print(L.round().to_dict())
