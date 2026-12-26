import pandas as pd, numpy as np, warnings, time; warnings.filterwarnings('ignore')
T0=time.time()
D='/kaggle/input/competitions/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027/'; O='/kaggle/working/'
def wrap(a): return (a+180)%360-180
def feats(x,y,s,lo=0):
    n=len(x)
    if n-lo<15: return None
    xs=pd.Series(x).rolling(3,center=True,min_periods=1).mean().values; ys=pd.Series(y).rolling(3,center=True,min_periods=1).mean().values
    h=np.degrees(np.arctan2(np.gradient(xs),np.gradient(ys)))
    dh=np.abs(wrap(np.diff(h,prepend=h[0]))); dh[s<1.5]=0
    t5=pd.Series(dh).rolling(5,center=True,min_periods=1).sum().values
    runmax=np.maximum.accumulate(s); ok=np.zeros(n,bool); ok[max(lo,8):n-6]=True; ok&=runmax>=4
    ds=np.diff(s,prepend=s[0])*10
    base=dict(vmax=s[lo:].max(),acc0=ds[lo+1:lo+10].max())
    if not ok.any(): return base
    k=int(np.argmax(np.where(ok,t5,-1)))
    cm=lambda a: np.degrees(np.arctan2(np.sin(np.radians(a)).mean(),np.cos(np.radians(a)).mean()))
    pre=h[max(0,k-8):k-2]; post=h[k+3:k+8]
    ang=abs(wrap(cm(post)-cm(pre))) if len(pre)>1 and len(post)>1 else np.nan
    v_in=s[max(0,k-15):k].max(); w0=max(0,k-5); v_min=s[w0:k+5].min(); i_min=w0+int(np.argmin(s[w0:k+5]))
    base.update(angle=ang,v_in=v_in,v_min=v_min,ret=v_min/v_in if v_in>0 else np.nan,decel=-ds[max(0,k-8):k+2].min(),
                accel_out=ds[i_min:i_min+10].max(),turnpk=t5[k],v_out=s[i_min:i_min+16].max(),t_break=(k-lo)/10)
    return base
pl=pd.read_csv(D+'players.csv'); cr=pd.read_csv(D+'combine_results.csv'); pos=pl.set_index('nfl_id').nfl_position
WR=set(pos[pos=='WR'].index)
# ---------- Combine features
ct=pd.read_csv(D+'combine_tracking.csv'); ct=ct[(ct.entity_type=='PLAYER')&ct.nfl_id.isin(WR)].sort_values(['event_id','time'])
rows=[]
for (ev,pid,dt,dn),g in ct.groupby(['event_id','nfl_id','drill_type','drill_name']):
    if dt=='FORTY_YARD_DASH':
        s=g.s.values; ds=np.diff(s,prepend=s[0])*10; rows.append(dict(nfl_id=pid,drill=dn,vmax40=s.max(),acc40=ds[1:10].max())); continue
    if dt!='SKILL_DRILLS_WR' or 'ROUTE' not in dn: continue
    m=feats(g.x.values,g.y.values,g.s.values)
    if m and 'angle' in m: m.update(nfl_id=pid,drill=dn); rows.append(m)
C=pd.DataFrame(rows)
fc=['vmax','acc0','angle','v_in','v_min','ret','decel','accel_out','turnpk','v_out']
R=C[C.drill.str.contains('ROUTE')].copy()
for c in fc: R[c]=R[c]-R.groupby('drill')[c].transform('mean')
CP=R.groupby('nfl_id')[fc].mean().add_prefix('cmb_'); CP['cmb_n']=R.groupby('nfl_id').size()
CP=CP.join(C.groupby('nfl_id')[['vmax40','acc40']].max())
print('combine WR players',len(CP),round(time.time()-T0))
# ---------- in-game routes
pp=pd.read_csv(D+'player_play.csv',low_memory=False)
pp=pp[pp.nfl_id.isin(WR)&pp.route_ran.notna()&pp.separation_at_pass_forward.notna()&(pp.play_nullified_by_penalty!='Y')].copy()
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
pp['ytg_end']=np.where(pp.yardline_side==pp.possession_team,100-pp.yardline_number,pp.yardline_number)
cats=['route_ran','team_coverage_man_zone','team_coverage_type','receiver_alignment','offense_formation']
Xg=pp[cats+['cushion','down','yards_to_go','dropback_duration','ytg_end','quarter']].copy()
for c in cats: Xg[c]=Xg[c].astype('category').cat.codes
Xg['mot']=pp.in_motion_at_ball_snap.astype(float); Xg=Xg.astype(float); yg=pp.separation_at_pass_forward.values; oof=np.zeros(len(pp))
for tr,te in GroupKFold(5).split(Xg,yg,pp.nfl_id):
    oof[te]=HistGradientBoostingRegressor(max_iter=300,learning_rate=.05,categorical_features=list(range(len(cats))),random_state=0).fit(Xg.iloc[tr],yg[tr]).predict(Xg.iloc[te])
pp['soe']=yg-oof
keys=set(zip(pp.game_id,pp.play_id,pp.nfl_id))
G=[]
for yr in [2023,2024,2025]:
    for ch in pd.read_csv(D+f'game_tracking_{yr}.csv',usecols=['game_id','play_id','nfl_id','time','x','y','s','event'],chunksize=3_000_000):
        ch=ch[ch.nfl_id.isin(WR)]
        G.append(ch)
    print('read',yr,round(time.time()-T0))
G=pd.concat(G); G=G[[k in keys for k in zip(G.game_id,G.play_id,G.nfl_id)]].sort_values(['game_id','play_id','nfl_id','time'])
print('game frames',len(G),round(time.time()-T0))
rows=[]
for (gid,pid,nid),g in G.groupby(['game_id','play_id','nfl_id'],sort=False):
    ev=g.event.values; sn=np.where(ev=='ball_snap')[0]; pf=np.where(np.isin(ev,['pass_forward','qb_sack','qb_strip_sack','pass_shovel']))[0]
    if not len(sn): continue
    a=sn[0]; b=pf[pf>a][0]+1 if len(pf[pf>a]) else min(len(g),a+40)
    m=feats(g.x.values[a:b],g.y.values[a:b],g.s.values[a:b])
    if m: m.update(game_id=gid,play_id=pid,nfl_id=nid,dur=(b-a)/10); rows.append(m)
GP=pd.DataFrame(rows).merge(pp[['game_id','play_id','nfl_id','route_ran','soe','separation_at_pass_forward','team_coverage_man_zone']],on=['game_id','play_id','nfl_id'])
print('in-game route plays with feats',len(GP),round(time.time()-T0))
GP.to_csv(O+'game_route_feats.csv',index=False); CP.to_csv(O+'combine_wr.csv')
fam={'SLANT':'BREAK','OUT':'BREAK','IN':'BREAK','CROSS':'BREAK','POST':'BREAK','CORNER':'BREAK','ANGLE':'BREAK','HITCH':'STOP','GO':'VERT'}
GP['fam']=GP.route_ran.map(fam)
gf=['vmax','acc0','v_min','ret','decel','accel_out','turnpk','v_out','angle']
print('--- play-level corr with SOE (raw | within-player demeaned) by family')
for f in ['BREAK','STOP','VERT']:
    d=GP[GP.fam==f].dropna(subset=['soe']); line=f+f' n={len(d)} '
    for c in gf:
        dd=d[[c,'soe','nfl_id']].dropna()
        w=dd[[c,'soe']]-dd.groupby('nfl_id')[[c,'soe']].transform('mean')
        line+=f'{c}:{dd[c].corr(dd.soe):+.2f}|{w[c].corr(w.soe):+.2f} '
    print(line)
# player-level in-game traits (break routes for break feats; all for vmax/acc0)
B=GP[GP.fam.isin(['BREAK','STOP'])]
GPm=B.groupby('nfl_id')[gf].mean().add_prefix('g_'); GPm['g_vmax95']=GP.groupby('nfl_id').vmax.quantile(.95); GPm['g_n']=B.groupby('nfl_id').size()
S=pd.DataFrame({'soe_BREAK':GP[GP.fam=='BREAK'].groupby('nfl_id').soe.mean()})
P=CP.join(GPm,how='inner').join(S).join(cr.set_index('nfl_id')[['forty','combine_weight']])
P=P[P.g_n>=30]; print('players combine+game',len(P))
# split-half reliability of in-game player traits
B2=B.copy(); B2['h']=B2.groupby('nfl_id').cumcount()%2
rel={c:round((lambda r:2*r/(1+r))(B2.groupby(['nfl_id','h'])[c].mean().unstack().dropna().corr().iloc[0,1]),2) for c in gf}
print('in-game trait reliability',rel)
print('--- TRANSFER combine->game (r) and game trait->SOE_BREAK (r)')
for c in ['vmax','acc0','v_min','ret','decel','accel_out','turnpk','v_out']:
    print(f'{c:10s} transfer r={P["cmb_"+c].corr(P["g_"+c]):+.2f}  game->soe r={P["g_"+c].corr(P.soe_BREAK):+.2f}  cmb->soe r={P["cmb_"+c].corr(P.soe_BREAK):+.2f}')
print('vmax40 -> g_vmax95',round(P.vmax40.corr(P.g_vmax95),2),' forty->g_vmax95',round(P.forty.corr(P.g_vmax95),2),' g_vmax95->soe',round(P.g_vmax95.corr(P.soe_BREAK),2))
print('done',round(time.time()-T0))
