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
for yr in [2023,2024,2025]:
    for ch in pd.read_csv(D+f'game_tracking_{yr}.csv',usecols=['game_id','play_id','nfl_id','s'],chunksize=4_000_000):
        M.append(ch.groupby(['game_id','play_id','nfl_id']).s.max())
M=pd.concat(M).groupby(level=[0,1,2]).max().reset_index()
GV=M.groupby('nfl_id').s.agg(g_v95=lambda v:v.quantile(.95),g_plays='size')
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
rng=np.random.default_rng(0)
def bc(a,b,B=1500):
    d=pd.concat([a,b],axis=1).dropna().values; n=len(d)
    if n<15: return f'n={n}'
    r0=np.corrcoef(d.T)[0,1]; bs=[np.corrcoef(d[rng.integers(0,n,n)].T)[0,1] for _ in range(B)]
    return f'{r0:+.2f}[{np.percentile(bs,2.5):+.2f},{np.percentile(bs,97.5):+.2f}]n{n}'
print('=== TOP SPEED TRANSFER: vmax40 vs g_v95 | forty vs g_v95 (players with >=50 plays)')
Q=P[P.g_plays>=50]
for g in ['WR','TE','DB','RB','LB','EDGE','DL','OL','ALL']:
    d=Q if g=='ALL' else Q[Q.grp==g]
    print(g,'vmax40',bc(d.vmax40,d.g_v95),'forty',bc(d.forty,d.g_v95),'acc40',bc(d.acc40,d.g_v95))
print('=== DL/EDGE get-off & pressure (>=50 rushes)')
Q=P[(P.n_rush>=50)&P.grp.isin(['DL','EDGE'])]
for x in ['ten_yd_split','forty','acc40','t5y40','d05_40','dl_acc1','dl_d05','dl_d10','dl_t3','dl_vmax','dl_decel','vertical','broad_jump','three_cone','short_shuttle','combine_weight','ngs_athleticism_score','draft_overall_pick']:
    print(f'{x:22s} getoff {bc(Q[x],Q.getoff):26s} press {bc(Q[x],Q.press_rate)}')
print('getoff vs press_rate',bc(Q.getoff,Q.press_rate))
print('=== OL pressure allowed (>=100 pass pro)')
Q=P[(P.n_pro>=100)]
for x in ['ten_yd_split','forty','acc40','short_shuttle','three_cone','ol_acc1','ol_d05','ol_d10','ol_t3','ol_vmax','ol_decel','combine_weight','bench_reps','ngs_athleticism_score','draft_overall_pick']:
    print(f'{x:22s} pa {bc(Q[x],Q.press_allowed):26s} ppp {bc(Q[x],Q.ppp)}')
print('=== WR/TE YACOE (>=15 rec)')
Q=P[(P.n_rec>=15)&P.grp.isin(['WR','TE','RB'])]
for x in ['vmax40','acc40','t10y40','forty','ten_yd_split','g_v95','combine_weight','short_shuttle','three_cone','draft_overall_pick']:
    print(f'{x:22s} yacoe {bc(Q[x],Q.yacoe)}')
print('done',round(time.time()-T0))
