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
