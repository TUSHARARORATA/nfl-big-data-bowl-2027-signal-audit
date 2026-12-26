import pandas as pd, numpy as np, warnings, time; warnings.filterwarnings('ignore')
T0=time.time(); D='/kaggle/input/competitions/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027/'
pl=pd.read_csv(D+'players.csv'); cr=pd.read_csv(D+'combine_results.csv').set_index('nfl_id'); pos=pl.set_index('nfl_id').nfl_position
grp=pos.map({'WR':'WR','TE':'TE','CB':'DB','SS':'DB','FS':'DB','DB':'DB','T':'OL','G':'OL','C':'OL','DE':'DL','DT':'DL','NT':'DL','OLB':'EDGE','ILB':'LB','MLB':'LB','RB':'RB','FB':'RB'})
ct=pd.read_csv(D+'combine_tracking.csv'); ct=ct[ct.entity_type=='PLAYER'].sort_values(['event_id','time'])
rows=[]
for (ev,pid,dt,dn),g in ct.groupby(['event_id','nfl_id','drill_type','drill_name']):
    s=g.s.values; x=g.x.values; y=g.y.values
    mv=np.where(s>0.5)[0]
    if len(mv)==0 or len(s)<12: continue
    a=max(mv[0]-1,0); d=np.hypot(x-x[a],y-y[a]); ds=np.diff(s,prepend=s[0])*10
    r=dict(nfl_id=pid,dt=dt,dn=dn,vmax=s.max(),acc1=ds[a+1:a+11].max(),d05=d[min(a+5,len(d)-1)],d10=d[min(a+10,len(d)-1)],
           t3=(np.argmax(s[a:]>=3)/10 if (s[a:]>=3).any() else np.nan),t5y=(np.argmax(d>=5)-a)/10 if (d>=5).any() else np.nan,
           t10y=(np.argmax(d>=10)-a)/10 if (d>=10).any() else np.nan,decel=-ds[a:].min())
    rows.append(r)
C=pd.DataFrame(rows); print('combine attempts',len(C),round(time.time()-T0))
F40=C[C.dt=='FORTY_YARD_DASH'].groupby('nfl_id').agg(vmax40=('vmax','max'),acc40=('acc1','max'),t5y40=('t5y','min'),t10y40=('t10y','min'),d05_40=('d05','max'))
def drillfeat(dtype,cols,pref):
    X=C[C.dt==dtype].copy()
    for c in cols: X[c]=X[c]-X.groupby('dn')[c].transform('mean')
    X['h']=X.groupby('nfl_id').cumcount()%2
    rel={c:round((lambda r:2*r/(1+r))(X.groupby(['nfl_id','h'])[c].mean().unstack().dropna().corr().iloc[0,1]),2) for c in cols}
    print(pref,'drill reliab',rel)
    return X.groupby('nfl_id')[cols].mean().add_prefix(pref)
DLf=drillfeat('SKILL_DRILLS_DL',['acc1','d05','d10','t3','vmax','decel'],'dl_')
OLf=drillfeat('SKILL_DRILLS_OL',['acc1','d05','d10','t3','vmax','decel'],'ol_')
DBf=drillfeat('SKILL_DRILLS_DB',['acc1','d05','d10','t3','vmax','decel'],'db_')
# in-game top speed per player (95th pct of per-play max)
M=[]
for yr in []:
    for ch in pd.read_csv(D+f'game_tracking_{yr}.csv',usecols=['game_id','play_id','nfl_id','s'],chunksize=4_000_000):
        M.append(ch.groupby(['game_id','play_id','nfl_id']).s.max())
GV=pd.DataFrame(columns=['g_v95','g_plays'])
print('in-game speed players',len(GV),round(time.time()-T0))
pp=pd.read_csv(D+'player_play.csv',low_memory=False)
def rel_split(df,col):
    d=df[['nfl_id',col]].dropna().copy(); d['h']=d.groupby('nfl_id').cumcount()%2; hh=d.groupby(['nfl_id','h'])[col].mean().unstack().dropna()
    n=d.groupby('nfl_id').size(); hh=hh[n.reindex(hh.index)>=20]; r=hh.corr().iloc[0,1]; return round(2*r/(1+r),2)
rush=pp[pp.player_get_off.notna()].copy(); rush['press']=rush.time_to_pressure.notna().astype(float)
OUT_DL=rush.groupby('nfl_id').agg(getoff=('player_get_off','median'),press_rate=('press','mean'),n_rush=('press','size'))
print('get_off reliab',rel_split(rush,'player_get_off'),'press reliab',rel_split(rush,'press'))
pro=pp[pp.pressure_allowed.notna()&pp.nfl_id.map(grp).eq('OL')].copy(); pro['pa']=pro.pressure_allowed.astype(float)
OUT_OL=pro.groupby('nfl_id').agg(press_allowed=('pa','mean'),ppp=('peak_pressure_probability_allowed','mean'),n_pro=('pa','size'))
print('OL press_allowed reliab',rel_split(pro,'pa'),'ppp reliab',rel_split(pro,'peak_pressure_probability_allowed'))
rec=pp[pp.yards_after_catch.notna()&pp.expected_yards_after_catch.notna()].copy(); rec['yacoe']=rec.yards_after_catch-rec.expected_yards_after_catch
OUT_Y=rec.groupby('nfl_id').agg(yacoe=('yacoe','mean'),n_rec=('yacoe','size'))
print('YACOE reliab',rel_split(rec,'yacoe'))
P=pd.DataFrame({'grp':grp}).join(cr[['forty','ten_yd_split','three_cone','short_shuttle','vertical','broad_jump','bench_reps','combine_weight','ngs_athleticism_score']]).join(F40).join(GV).join(DLf).join(OLf).join(DBf).join(OUT_DL).join(OUT_OL).join(OUT_Y)
P=P.join(pl.set_index('nfl_id')[['display_name','draft_overall_pick']])
P.to_csv('/kaggle/working/players_all.csv')

import statsmodels.formula.api as smf
from sklearn.model_selection import KFold
from sklearn.linear_model import LinearRegression
Q=P[(P.n_rush>=50)&P.grp.isin(['DL','EDGE'])].copy(); Q['pos']=pos.reindex(Q.index)
Q['dt']=Q.pos.isin(['DT','NT']).astype(int)
print('positions',Q.pos.value_counts().to_dict())
def pc(x,y,ctrl,d):
    d=d[[x,y]+ctrl].dropna(); n=len(d)
    rx=smf.ols(f'{x}~'+'+'.join(ctrl),d).fit().resid; ry=smf.ols(f'{y}~'+'+'.join(ctrl),d).fit().resid
    r=np.corrcoef(rx,ry)[0,1]; rng=np.random.default_rng(1); bs=[]
    for _ in range(1500):
        i=rng.integers(0,n,n); bs.append(np.corrcoef(rx.values[i],ry.values[i])[0,1])
    return f'{r:+.2f}[{np.percentile(bs,2.5):+.2f},{np.percentile(bs,97.5):+.2f}]n{n}'
for x in ['ten_yd_split','forty','acc40','t5y40','dl_acc1','dl_vmax','dl_decel','dl_d05','vertical','broad_jump','three_cone','short_shuttle','ngs_athleticism_score']:
    print(f'{x:22s} | ctrl wt+dt: getoff {pc(x,"getoff",["combine_weight","dt"],Q):24s} press {pc(x,"press_rate",["combine_weight","dt"],Q)}')
def cv(cols,y,d):
    d=d[cols+[y]].dropna(); X=d[cols].values; Y=d[y].values; pr=np.zeros(len(d))
    for rep in range(20):
        for tr,te in KFold(5,shuffle=True,random_state=rep).split(X):
            pr[te]+=LinearRegression().fit(X[tr],Y[tr]).predict(X[te])/20
    return round(1-((Y-pr)**2).sum()/((Y-Y.mean())**2).sum(),3),len(d)
base=['combine_weight','dt']
for y in ['getoff','press_rate']:
    print(y,'base',cv(base,y,Q),'+10yd',cv(base+['ten_yd_split'],y,Q),'+trk(vmax,decel,acc40)',cv(base+['dl_vmax','dl_decel','acc40'],y,Q),'+both',cv(base+['ten_yd_split','dl_vmax','dl_decel','acc40'],y,Q),'+broad',cv(base+['broad_jump'],y,Q))
    d=Q.dropna(subset=['ten_yd_split','dl_vmax','dl_decel','acc40',y])
    print(y,'same-sample base',cv(base,y,d),'+10yd',cv(base+['ten_yd_split'],y,d),'+trk',cv(base+['dl_vmax','dl_decel','acc40'],y,d),'+both',cv(base+['ten_yd_split','dl_vmax','dl_decel','acc40'],y,d))
Z=Q[['getoff','press_rate','combine_weight','dt','ten_yd_split','dl_vmax','dl_decel','acc40']].dropna(); Z=(Z-Z.mean())/Z.std()
print(smf.ols('getoff~combine_weight+dt+ten_yd_split+dl_vmax+dl_decel+acc40',Z).fit().summary().tables[1])
print('DL drills by name',C[C.dt=='SKILL_DRILLS_DL'].dn.value_counts().head(12).to_dict())
# per-drill reliability + partial corr of vmax per DL drill
X=C[C.dt=='SKILL_DRILLS_DL']
for dn,g in X.groupby('dn'):
    if g.nfl_id.nunique()<60: continue
    v=g.groupby('nfl_id')[['vmax','acc1','decel']].mean().add_prefix('x_'); W=Q.join(v,how='inner')
    print(f'{dn[:40]:40s} n{len(W)} vmax {pc("x_vmax","getoff",base,W)} acc1 {pc("x_acc1","getoff",base,W)} decel {pc("x_decel","getoff",base,W)}')
