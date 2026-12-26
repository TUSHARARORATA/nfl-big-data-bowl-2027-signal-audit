import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
D='/kaggle/input/competitions/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027/'
O='/kaggle/working/'
def wrap(a): return (a+180)%360-180
def break_metrics(x,y,s,lo=0,hi=None):
    n=len(x); hi=n if hi is None else min(hi,n)
    if hi-lo<20: return None
    xs=pd.Series(x).rolling(3,center=True,min_periods=1).mean().values
    ys=pd.Series(y).rolling(3,center=True,min_periods=1).mean().values
    h=np.degrees(np.arctan2(np.gradient(xs),np.gradient(ys)))
    dh=np.abs(wrap(np.diff(h,prepend=h[0]))); dh[s<1.5]=0
    t5=pd.Series(dh).rolling(5,center=True,min_periods=1).sum().values
    runmax=np.maximum.accumulate(s)
    ok=np.zeros(n,bool); ok[max(lo,10):hi-8]=True; ok&=runmax>=4
    if not ok.any(): return None
    k=int(np.argmax(np.where(ok,t5,-1)))
    pre=h[k-8:k-3]; post=h[k+3:k+8]
    if len(pre)<3 or len(post)<3: return None
    cm=lambda a: np.degrees(np.arctan2(np.sin(np.radians(a)).mean(),np.cos(np.radians(a)).mean()))
    ang=abs(wrap(cm(post)-cm(pre)))
    v_in=s[max(0,k-15):k].max(); v_min=s[max(0,k-5):k+5].min(); v_out=s[k+1:k+16].max()
    if v_in<4 or ang<25: return None
    ds=np.diff(s)*10; decel=-ds[max(0,k-8):k+2].min()
    return dict(k=k,angle=ang,v_in=v_in,v_min=v_min,v_out=v_out,ret=v_min/v_in,decel=decel)

pl=pd.read_csv(D+'players.csv'); cr=pd.read_csv(D+'combine_results.csv')
pos=pl.set_index('nfl_id').nfl_position
ct=pd.read_csv(D+'combine_tracking.csv')
w=ct[(ct.drill_type=='SKILL_DRILLS_WR')&(ct.entity_type=='PLAYER')]
w=w[w.drill_name.str.contains('ROUTE')&~w.drill_name.str.contains('GO_ROUTE|FADE')].sort_values(['event_id','time'])
rows=[]
for (ev,pid,dn),g in w.groupby(['event_id','nfl_id','drill_name']):
    m=break_metrics(g.x.values,g.y.values,g.s.values)
    if m: m.update(event_id=ev,nfl_id=pid,drill=dn); rows.append(m)
cb=pd.DataFrame(rows)
print('combine breaks',len(cb),'players',cb.nfl_id.nunique()); print(cb.groupby('drill')[['angle','ret','v_in']].median().round(2).to_string())
# expected retention given angle & approach speed (polynomial OLS)
X=np.c_[np.ones(len(cb)),cb.angle/90,(cb.angle/90)**2,(cb.angle/90)**3,cb.v_in,cb.v_in*cb.angle/90]
beta=np.linalg.lstsq(X,cb.ret.values,rcond=None)[0]; cb['ret_exp']=X@beta; cb['res']=cb.ret-cb.ret_exp
print('R2 of expectation',1-cb.res.var()/cb.ret.var())
# player CROE with EB shrinkage
g=cb.groupby('nfl_id').res.agg(['mean','count','var'])
se2=cb.res.var()-g['mean'].var(); tau2=max(g['mean'].var()-cb.res.var()/g['count'].mean(),1e-5)
sig2=cb.groupby('nfl_id').res.var().mean()
g['croe']=g['mean']*g['count']/(g['count']+sig2/tau2)
# split-half reliability
cb['half']=cb.groupby('nfl_id').cumcount()%2
hh=cb.groupby(['nfl_id','half']).res.mean().unstack().dropna()
r=hh.corr().iloc[0,1]; print('split-half r',round(r,3),'Spearman-Brown',round(2*r/(1+r),3),'tau2/sig2',round(tau2/sig2,3))
# ---- in-game separation over expected
pp=pd.read_csv(D+'player_play.csv',low_memory=False)
pp=pp[(pp.nfl_id.map(pos)=='WR')&pp.route_ran.notna()&pp.separation_at_pass_forward.notna()&(pp.play_nullified_by_penalty!='Y')].copy()
pp['ytg_end']=np.where(pp.yardline_side==pp.possession_team,100-pp.yardline_number,pp.yardline_number)
pp['scorediff']=pp.pre_snap_home_score-pp.pre_snap_visitor_score
cats=['route_ran','team_coverage_man_zone','team_coverage_type','receiver_alignment','offense_formation']
for c in cats: pp[c]=pp[c].astype('category').cat.codes
feats=cats+['cushion','down','yards_to_go','dropback_duration','ytg_end','quarter','in_motion_at_ball_snap']
pp['in_motion_at_ball_snap']=pp.in_motion_at_ball_snap.astype(float)
Xg=pp[feats].astype(float); yg=pp.separation_at_pass_forward.values
pp['sep_exp']=np.nan
for tr,te in GroupKFold(5).split(Xg,yg,pp.nfl_id):
    m=HistGradientBoostingRegressor(max_iter=300,learning_rate=.05,categorical_features=list(range(len(cats))),random_state=0).fit(Xg.iloc[tr],yg[tr])
    pp.iloc[te,pp.columns.get_loc('sep_exp')]=m.predict(Xg.iloc[te])
pp['soe']=pp.separation_at_pass_forward-pp.sep_exp
print('sep model OOF R2',round(1-pp.soe.var()/np.var(yg),3))
rr=pd.read_csv(D+'player_play.csv',usecols=['route_ran'],low_memory=False).route_ran
codes=dict(enumerate(rr.astype('category').cat.categories))
pp['route']=pp.route_ran.map(codes)
fam={'SLANT':'BREAK','OUT':'BREAK','IN':'BREAK','CROSS':'BREAK','POST':'BREAK','CORNER':'BREAK','ANGLE':'BREAK','HITCH':'STOP','GO':'VERT'}
pp['fam']=pp.route.map(fam)
def eb(df):
    a=df.groupby('nfl_id').soe.agg(['sum','count','mean'])
    s2=df.soe.var(); t2=max(a['mean'].var()-s2/a['count'].mean(),1e-4)
    return a['sum']/(a['count']+s2/t2), a['count']
P=g[['croe','count']].rename(columns={'count':'n_breaks'})
for f in ['BREAK','STOP','VERT']:
    v,c=eb(pp[pp.fam==f]); P['soe_'+f]=v; P['n_'+f]=c
v,c=eb(pp); P['soe_ALL']=v
P=P.join(cr.set_index('nfl_id')[['forty','ten_yd_split','three_cone','short_shuttle','vertical','broad_jump','combine_weight','combine_height','ngs_athleticism_score','ngs_final_score']])
P=P.join(pl.set_index('nfl_id')[['display_name','draft_year','draft_overall_pick']]); P['pick']=P.draft_overall_pick.fillna(300)
P=P[P.n_BREAK>=30]
print('players with croe & >=30 break routes',len(P))
rng=np.random.default_rng(0)
def boot(a,b,B=2000):
    d=pd.concat([a,b],axis=1).dropna().values; n=len(d)
    if n<15: return n,np.nan,np.nan,np.nan
    r0=np.corrcoef(d.T)[0,1]; bs=[np.corrcoef(d[rng.integers(0,n,n)].T)[0,1] for _ in range(B)]
    return n,round(r0,3),round(np.percentile(bs,2.5),3),round(np.percentile(bs,97.5),3)
for x in ['croe','forty','ten_yd_split','three_cone','short_shuttle','vertical','broad_jump','combine_weight','ngs_athleticism_score','pick']:
    print(f'{x:22s}', 'BREAK',boot(P[x],P.soe_BREAK),'STOP',boot(P[x],P.soe_STOP),'VERT',boot(P[x],P.soe_VERT))
import statsmodels.formula.api as smf
Z=P[['soe_BREAK','croe','forty','combine_weight','pick']].dropna(); Z=(Z-Z.mean())/Z.std()
print(smf.ols('soe_BREAK~croe+forty+combine_weight+pick',Z).fit().summary().tables[1])
print('corr croe vs forty/ten/weight',P[['croe','forty','ten_yd_split','combine_weight','pick']].corr().croe.round(2).to_dict())
cb.to_csv(O+'combine_breaks.csv',index=False); P.to_csv(O+'wr_players.csv'); pp[['game_id','play_id','nfl_id','route','fam','separation_at_pass_forward','sep_exp','soe','target']].to_csv(O+'wr_routes.csv',index=False)
print(P.sort_values('croe',ascending=False)[['display_name','croe','soe_BREAK','forty','pick']].head(8).round(3).to_string())
