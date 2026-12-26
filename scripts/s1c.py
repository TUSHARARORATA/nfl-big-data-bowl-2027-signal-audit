import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
D='/kaggle/input/competitions/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027/'
def wrap(a): return (a+180)%360-180
def feats(x,y,s):
    n=len(x)
    if n<20: return None
    xs=pd.Series(x).rolling(3,center=True,min_periods=1).mean().values; ys=pd.Series(y).rolling(3,center=True,min_periods=1).mean().values
    h=np.degrees(np.arctan2(np.gradient(xs),np.gradient(ys)))
    dh=np.abs(wrap(np.diff(h,prepend=h[0]))); dh[s<1.5]=0
    t5=pd.Series(dh).rolling(5,center=True,min_periods=1).sum().values
    runmax=np.maximum.accumulate(s); ok=np.zeros(n,bool); ok[10:n-8]=True; ok&=runmax>=4
    if not ok.any(): return None
    k=int(np.argmax(np.where(ok,t5,-1)))
    ds=np.diff(s,prepend=s[0])*10
    v_in=s[max(0,k-15):k].max(); v_min=s[max(0,k-5):k+5].min(); i_min=max(0,k-5)+int(np.argmin(s[max(0,k-5):k+5]))
    post=s[i_min:]; 
    t_rec=np.argmax(post>=0.7*v_in)/10 if (post>=0.7*v_in).any() else np.nan
    pre=s[:i_min+1]; above=np.where(pre>=0.9*v_in)[0]; t_dec=(i_min-above[-1])/10 if len(above) else np.nan
    return dict(v_in=v_in,v_min=v_min,v_out=s[i_min:i_min+16].max(),ret=v_min/v_in,decel=-ds[max(0,k-8):k+2].min(),
                accel_out=ds[i_min:i_min+10].max(),t_rec=t_rec,t_dec=t_dec,t_break=k/10,vmax=s.max(),
                acc0=ds[1:8].max(),t_to4=(np.argmax(s>=4)/10 if (s>=4).any() else np.nan),dur=n/10,turnpk=t5[k])
ct=pd.read_csv(D+'combine_tracking.csv'); ct=ct[ct.entity_type=='PLAYER'].sort_values(['event_id','time'])
res={}
for grp,flt in [('WR',ct.drill_type=='SKILL_DRILLS_WR'),('DB',ct.drill_type=='SKILL_DRILLS_DB')]:
    w=ct[flt]
    rows=[]
    for (ev,pid,dn),g in w.groupby(['event_id','nfl_id','drill_name']):
        m=feats(g.x.values,g.y.values,g.s.values)
        if m: m.update(nfl_id=pid,drill=dn); rows.append(m)
    F=pd.DataFrame(rows); cols=[c for c in F.columns if c not in('nfl_id','drill')]
    for c in cols: F[c+'_r']=F[c]-F.groupby('drill')[c].transform('mean')
    F['half']=F.groupby('nfl_id').cumcount()%2
    out={}
    for c in cols:
        hh=F.groupby(['nfl_id','half'])[c+'_r'].mean().unstack().dropna(); r=hh.corr().iloc[0,1]; out[c]=round(2*r/(1+r),2)
    print(grp,'attempts',len(F),'players',F.nfl_id.nunique())
    F.to_csv(f'/kaggle/working/feat_{grp}.csv',index=False)

import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
D='/kaggle/input/competitions/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027/'; O='/kaggle/working/'
pl=pd.read_csv(D+'players.csv'); cr=pd.read_csv(D+'combine_results.csv'); pos=pl.set_index('nfl_id').nfl_position
F=pd.read_csv(O+'feat_WR.csv')
F=F[F.drill.str.contains('ROUTE')]
cols=['accel_out','acc0','decel','v_min','vmax','turnpk','v_in','ret']
P=F.groupby('nfl_id')[[c+'_r' for c in cols]].mean(); P.columns=cols; P['n_att']=F.groupby('nfl_id').size()
pp=pd.read_csv(D+'player_play.csv',low_memory=False)
pp=pp[(pp.nfl_id.map(pos)=='WR')&pp.route_ran.notna()&pp.separation_at_pass_forward.notna()&(pp.play_nullified_by_penalty!='Y')].copy()
pp['route']=pp.route_ran
pp['ytg_end']=np.where(pp.yardline_side==pp.possession_team,100-pp.yardline_number,pp.yardline_number)
cats=['route_ran','team_coverage_man_zone','team_coverage_type','receiver_alignment','offense_formation']
for c in cats: pp[c]=pp[c].astype('category').cat.codes
pp['in_motion_at_ball_snap']=pp.in_motion_at_ball_snap.astype(float)
feats=cats+['cushion','down','yards_to_go','dropback_duration','ytg_end','quarter','in_motion_at_ball_snap']
Xg=pp[feats].astype(float); yg=pp.separation_at_pass_forward.values; oof=np.zeros(len(pp))
for tr,te in GroupKFold(5).split(Xg,yg,pp.nfl_id):
    m=HistGradientBoostingRegressor(max_iter=300,learning_rate=.05,categorical_features=list(range(len(cats))),random_state=0).fit(Xg.iloc[tr],yg[tr]); oof[te]=m.predict(Xg.iloc[te])
pp['sep_exp']=oof; pp['soe']=yg-oof
print('sep OOF R2',round(1-pp.soe.var()/yg.var(),3),'n',len(pp))
fam={'SLANT':'BREAK','OUT':'BREAK','IN':'BREAK','CROSS':'BREAK','POST':'BREAK','CORNER':'BREAK','ANGLE':'BREAK','HITCH':'STOP','GO':'VERT'}
pp['fam']=pp.route.map(fam)
pp[['game_id','play_id','nfl_id','route','fam','separation_at_pass_forward','sep_exp','soe','target','team_coverage_man_zone','dropback_duration']].to_csv(O+'wr_routes.csv',index=False)
def eb(df):
    a=df.groupby('nfl_id').soe.agg(['sum','count','mean']); s2=df.soe.var(); t2=max(a['mean'].var()-s2/a['count'].mean(),1e-4)
    # reliability of player soe: split half
    d=df.copy(); d['h']=d.groupby('nfl_id').cumcount()%2; hh=d.groupby(['nfl_id','h']).soe.mean().unstack(); hh=hh[a['count'].reindex(hh.index)>=40].dropna(); r=hh.corr().iloc[0,1]
    return a['sum']/(a['count']+s2/t2), a['count'], round(2*r/(1+r),2)
for f in ['BREAK','STOP','VERT']:
    v,c,rel=eb(pp[pp.fam==f]); P['soe_'+f]=v; P['n_'+f]=c; print('SOE',f,'rows',int(c.sum()),'reliab',rel)
P=P.join(cr.set_index('nfl_id')[['forty','ten_yd_split','three_cone','short_shuttle','vertical','broad_jump','combine_weight','combine_height','ngs_athleticism_score']])
P=P.join(pl.set_index('nfl_id')[['display_name','draft_year','draft_overall_pick']]); P['pick']=P.draft_overall_pick.fillna(300)
P=P[P.n_BREAK>=30]; print('players',len(P))
rng=np.random.default_rng(0)
def boot(a,b,B=2000):
    d=pd.concat([a,b],axis=1).dropna().values; n=len(d)
    if n<15: return f'n={n}'
    r0=np.corrcoef(d.T)[0,1]; bs=[np.corrcoef(d[rng.integers(0,n,n)].T)[0,1] for _ in range(B)]
    return f'{r0:+.2f} [{np.percentile(bs,2.5):+.2f},{np.percentile(bs,97.5):+.2f}] n={n}'
for x in cols+['forty','ten_yd_split','three_cone','short_shuttle','vertical','broad_jump','combine_weight','ngs_athleticism_score','pick']:
    print(f'{x:14s} B {boot(P[x],P.soe_BREAK):28s} S {boot(P[x],P.soe_STOP):28s} V {boot(P[x],P.soe_VERT)}')
P.to_csv(O+'wr_players.csv')
