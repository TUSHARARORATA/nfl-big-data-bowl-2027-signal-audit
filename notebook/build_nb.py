import json
cells=[]
def md(s): cells.append({"cell_type":"markdown","metadata":{},"source":s.strip("\n")})
def code(s): cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.strip("\n")})
md("""
# Does It Travel? A Combine-to-Sunday Signal Audit
**NFL Big Data Bowl 2027 — companion notebook.**

For every Combine sensor trait we ask three questions, in order:
1. **Stable?** Does the same player produce the same reading across drill attempts (split-half reliability)?
2. **Travels?** Does the Combine reading predict the *same* trait measured in 2023-25 NFL game tracking?
3. **Matters?** Does the trait relate to an outcome teams value (separation, pressure), after controlling for size and role?

One shared movement function is used on Combine drills *and* game plays, so the trait means the same thing in both places.
""")
code(r'''
import pandas as pd, numpy as np, warnings, time, os
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, KFold
from sklearn.linear_model import LinearRegression
warnings.filterwarnings('ignore'); T0=time.time()
D=[os.path.join(r,'') for r,_,f in os.walk('/kaggle/input') if 'players.csv' in f][0]
OK=dict(blue='#0072B2',orange='#E69F00',green='#009E73',red='#D55E00',purple='#CC79A7',sky='#56B4E9',grey='#999999',ink='#222222')
plt.rcParams.update({'figure.dpi':130,'axes.spines.top':False,'axes.spines.right':False,'font.size':10,'axes.titleweight':'bold','axes.titlesize':12})
rng=np.random.default_rng(2027)
def wrap(a): return (a+180)%360-180
def boot_r(a,b,B=1000):
    d=pd.concat([a,b],axis=1).dropna().values; n=len(d)
    if n<15: return np.nan,np.nan,np.nan,n
    r0=np.corrcoef(d.T)[0,1]; bs=[np.corrcoef(d[rng.integers(0,n,n)].T)[0,1] for _ in range(B)]
    return r0,np.percentile(bs,2.5),np.percentile(bs,97.5),n
def sb_rel(df,col,minn=2):
    d=df[['nfl_id',col]].dropna().copy(); d['h']=d.groupby('nfl_id').cumcount()%2
    hh=d.groupby(['nfl_id','h'])[col].mean().unstack().dropna()
    n=d.groupby('nfl_id').size(); hh=hh[n.reindex(hh.index)>=minn]
    r=hh.corr().iloc[0,1]; return 2*r/(1+r)
''')
md("""
## 1. One movement function for both worlds
`move_traits` takes a 10 Hz path (x, y, speed) and returns: **top speed**, **first-second burst** (peak acceleration in the first second of motion), and — around the sharpest turn — **deceleration into the break**, **speed kept through the break**, **re-acceleration out of the break** and **turn sharpness**. Acceleration is derived from speed changes (the provided `a` is unsigned).
""")
code(r'''
def move_traits(x,y,s):
    n=len(x)
    if n<15: return None
    mv=np.where(s>0.5)[0]; a0=max(mv[0]-1,0) if len(mv) else 0
    ds=np.diff(s,prepend=s[0])*10
    out=dict(top_speed=s.max(),burst=ds[a0+1:a0+11].max() if a0+2<n else np.nan)
    xs=pd.Series(x).rolling(3,center=True,min_periods=1).mean().values; ys=pd.Series(y).rolling(3,center=True,min_periods=1).mean().values
    h=np.degrees(np.arctan2(np.gradient(xs),np.gradient(ys)))
    dh=np.abs(wrap(np.diff(h,prepend=h[0]))); dh[s<1.5]=0
    t5=pd.Series(dh).rolling(5,center=True,min_periods=1).sum().values
    ok=np.zeros(n,bool); ok[8:n-6]=True; ok&=np.maximum.accumulate(s)>=4
    if not ok.any(): return out
    k=int(np.argmax(np.where(ok,t5,-1)))
    v_in=s[max(0,k-15):k].max(); w0=max(0,k-5); i_min=w0+int(np.argmin(s[w0:k+5])); v_min=s[i_min]
    out.update(break_decel=-ds[max(0,k-8):k+2].min(), speed_kept=v_min/v_in if v_in>0 else np.nan,
               reaccel=ds[i_min:i_min+10].max(), turn_sharpness=t5[k])
    return out
TRAITS=['top_speed','burst','break_decel','speed_kept','reaccel','turn_sharpness']
LABEL={'top_speed':'Top speed','burst':'First-second burst','break_decel':'Decel into break','speed_kept':'Speed kept through break','reaccel':'Re-accel out of break','turn_sharpness':'Turn sharpness'}
''')
md("## 2. Combine traits (6,310 drill attempts)\nEach attempt is compared with the mean of its own drill, so a slant and a gauntlet rep are on the same footing.")
code(r'''
pl=pd.read_csv(D+'players.csv'); cr=pd.read_csv(D+'combine_results.csv').set_index('nfl_id')
pos=pl.set_index('nfl_id').nfl_position
GRP={'WR':'WR','TE':'TE','CB':'DB','SS':'DB','FS':'DB','DB':'DB','T':'OL','G':'OL','C':'OL','DE':'DL/EDGE','DT':'DL/EDGE','NT':'DL/EDGE','OLB':'DL/EDGE','ILB':'LB','MLB':'LB','RB':'RB','FB':'RB'}
grp=pos.map(GRP)
ct=pd.read_csv(D+'combine_tracking.csv'); ct=ct[ct.entity_type=='PLAYER'].sort_values(['event_id','time'])
rows=[]
for (ev,pid,dt,dn),g in ct.groupby(['event_id','nfl_id','drill_type','drill_name']):
    m=move_traits(g.x.values,g.y.values,g.s.values)
    if m: m.update(nfl_id=pid,drill_type=dt,drill=dn); rows.append(m)
C=pd.DataFrame(rows)
for t in TRAITS: C[t+'_adj']=C[t]-C.groupby('drill')[t].transform('mean')
C['family']=np.where(C.drill_type=='FORTY_YARD_DASH','40-yard dash',np.where(C.drill_type.str.startswith('SKILL'),'Position drills','Agility tests'))
print(len(C),'attempts,',C.nfl_id.nunique(),'players |',round(time.time()-T0),'s')
''')
md("### Figure 1 — Which Combine sensor readings are stable player traits?")
code(r'''
R=[]
for fam,sub in [('40-yard dash',C[C.family=='40-yard dash']),('WR route drills',C[C.drill_type=='SKILL_DRILLS_WR']),('DB drills',C[C.drill_type=='SKILL_DRILLS_DB']),('DL drills',C[C.drill_type=='SKILL_DRILLS_DL']),('OL drills',C[C.drill_type=='SKILL_DRILLS_OL'])]:
    for t in TRAITS:
        if fam=='40-yard dash' and t not in ('top_speed','burst'): continue
        R.append(dict(family=fam,trait=t,rel=sb_rel(sub,t+'_adj')))
R=pd.DataFrame(R); REL=R.pivot(index='trait',columns='family',values='rel').reindex(TRAITS)
fig,ax=plt.subplots(figsize=(8.5,4.2))
cols=[OK['ink'],OK['blue'],OK['orange'],OK['red'],OK['green']]
fams=['40-yard dash','WR route drills','DB drills','DL drills','OL drills']
for j,(f,c) in enumerate(zip(fams,cols)):
    v=REL[f].values; yy=np.arange(len(TRAITS))+(j-2)*0.13
    ax.scatter(v,yy,color=c,s=38,label=f,zorder=3)
ax.axvspan(-1,0.5,color='#f2f2f2',zorder=0); ax.axvline(0.7,color=OK['grey'],ls='--',lw=1)
ax.text(0.71,len(TRAITS)-0.45,'0.7 = usable\nfor one player',fontsize=8,color=OK['grey'],va='top')
ax.text(-0.38,len(TRAITS)-0.45,'mostly noise',fontsize=8,color=OK['grey'],va='top')
ax.set_yticks(range(len(TRAITS))); ax.set_yticklabels([LABEL[t] for t in TRAITS]); ax.invert_yaxis()
ax.set_xlim(-0.4,1.02); ax.set_xlabel('Split-half reliability (Spearman-Brown), drill-adjusted')
ax.set_title('Only top speed is a reliable Combine sensor trait everywhere')
ax.legend(frameon=False,fontsize=8,loc='lower right'); plt.tight_layout(); plt.savefig('fig1_reliability.png',dpi=160); plt.show()
print(REL.round(2).to_string())
''')
md("## 3. The same traits in NFL games\nFor every rookie WR route with a recorded separation (37.5k routes), traits are measured from the snap to the throw. For every rookie at every position, in-game top speed = 95th percentile of per-play peak speed.")
code(r'''
pp=pd.read_csv(D+'player_play.csv',low_memory=False)
WR=set(pos[pos=='WR'].index)
wr=pp[pp.nfl_id.isin(WR)&pp.route_ran.notna()&pp.separation_at_pass_forward.notna()&(pp.play_nullified_by_penalty!='Y')].copy()
keys=pd.MultiIndex.from_frame(wr[['game_id','play_id','nfl_id']])
DBS=set(grp[grp=='DB'].index); pkeys=pd.MultiIndex.from_frame(wr[['game_id','play_id']].drop_duplicates())
PM=[]; WF=[]; DF=[]
for yr in [2023,2024,2025]:
    for ch in pd.read_csv(D+f'game_tracking_{yr}.csv',usecols=['game_id','play_id','nfl_id','time','x','y','s','event'],chunksize=3_000_000):
        PM.append(ch.groupby(['game_id','play_id','nfl_id']).s.max())
        c=ch[ch.nfl_id.isin(WR)]; WF.append(c[pd.MultiIndex.from_frame(c[['game_id','play_id','nfl_id']]).isin(keys)])
        c=ch[ch.nfl_id.isin(DBS)]; DF.append(c[pd.MultiIndex.from_frame(c[['game_id','play_id']]).isin(pkeys)])
PM=pd.concat(PM).groupby(level=[0,1,2]).max().reset_index()
GV=PM.groupby('nfl_id').s.agg(game_top_speed=lambda v:v.quantile(.95),game_plays='size')
WF=pd.concat(WF).sort_values(['game_id','play_id','nfl_id','time'])
rows=[]
for (gid,pid,nid),g in WF.groupby(['game_id','play_id','nfl_id'],sort=False):
    ev=g.event.values; sn=np.where(ev=='ball_snap')[0]
    if not len(sn): continue
    a=sn[0]; pf=np.where(np.isin(ev,['pass_forward','pass_shovel','qb_sack','qb_strip_sack']))[0]; pf=pf[pf>a]
    b=pf[0]+1 if len(pf) else min(len(g),a+40)
    m=move_traits(g.x.values[a:b],g.y.values[a:b],g.s.values[a:b])
    if m: m.update(game_id=gid,play_id=pid,nfl_id=nid); rows.append(m)
G=pd.DataFrame(rows)
print(len(G),'WR routes with traits |',round(time.time()-T0),'s')
''')
md("### Separation over expected (SOE)\nSeparation at the throw depends heavily on context. A gradient-boosted model predicts it from route, coverage (man/zone and shell), cushion, alignment, formation, down, distance, field position and dropback time; predictions are out-of-fold with players held out, so a player's skill cannot leak into his own baseline.")
code(r'''
wr['ytg_end']=np.where(wr.yardline_side==wr.possession_team,100-wr.yardline_number,wr.yardline_number)
cats=['route_ran','team_coverage_man_zone','team_coverage_type','receiver_alignment','offense_formation']
X=wr[cats+['cushion','down','yards_to_go','dropback_duration','ytg_end','quarter']].copy()
for c in cats: X[c]=X[c].astype('category').cat.codes
X['motion']=wr.in_motion_at_ball_snap.astype(float); X=X.astype(float); y=wr.separation_at_pass_forward.values; oof=np.zeros(len(wr))
for tr,te in GroupKFold(5).split(X,y,wr.nfl_id):
    oof[te]=HistGradientBoostingRegressor(max_iter=300,learning_rate=.05,categorical_features=list(range(len(cats))),random_state=0).fit(X.iloc[tr],y[tr]).predict(X.iloc[te])
wr['soe']=y-oof
print('Context model out-of-fold R2:',round(1-wr.soe.var()/y.var(),3))
BREAK=['SLANT','OUT','IN','CROSS','POST','CORNER','ANGLE','HITCH']
G=G.merge(wr[['game_id','play_id','nfl_id','route_ran','soe']],on=['game_id','play_id','nfl_id'])
Gb=G[G.route_ran.isin(BREAK)]
print('SOE reliability (breaking routes):',round(sb_rel(wr[wr.route_ran.isin(BREAK)],'soe',40),2))
''')
md("## 4. Does it travel? Combine trait vs the same trait on Sundays")
code(r'''
CW=C[C.drill_type=='SKILL_DRILLS_WR']
cmb=CW.groupby('nfl_id')[[t+'_adj' for t in TRAITS]].mean(); cmb.columns=TRAITS
f40=C[C.family=='40-yard dash'].groupby('nfl_id').agg(top_speed_40=('top_speed','max'),burst_40=('burst','max'))
gm=Gb.groupby('nfl_id')[TRAITS].mean(); gm['n']=Gb.groupby('nfl_id').size(); gm=gm[gm.n>=30]
soe=wr[wr.route_ran.isin(BREAK)].groupby('nfl_id').soe.agg(['mean','size']); soe=soe[soe['size']>=30]['mean'].rename('SOE')
TR=[]
for t in TRAITS:
    if t=='top_speed': a=f40.top_speed_40; b=GV.game_top_speed[GV.game_plays>=50].reindex(gm.index)
    elif t=='burst': a=f40.burst_40; b=gm.burst
    else: a=cmb[t]; b=gm[t]
    r,lo,hi,n=boot_r(a,b); rg=sb_rel(Gb,t,30)
    v,vlo,vhi,vn=boot_r(b,soe)
    TR.append(dict(trait=t,transfer=r,t_lo=lo,t_hi=hi,n=n,game_rel=rg,value=v,v_lo=vlo,v_hi=vhi))
TR=pd.DataFrame(TR).set_index('trait'); print(TR.round(2).to_string())
''')
md("### Figure 2 — Top speed travels at every position group; the stopwatch 40 says almost the same thing")
code(r'''
P=pd.DataFrame({'grp':grp}).join(f40).join(cr[['forty','ten_yd_split','combine_weight','broad_jump','vertical','three_cone','short_shuttle']]).join(GV)
Q=P[P.game_plays>=50].dropna(subset=['top_speed_40','game_top_speed'])
order=['WR','TE','DB','DL/EDGE','OL']; colr=dict(zip(order,[OK['blue'],OK['sky'],OK['orange'],OK['red'],OK['green']]))
fig,(ax,ax2)=plt.subplots(1,2,figsize=(11,4.3),gridspec_kw={'width_ratios':[1.35,1]})
for g in order:
    d=Q[Q.grp==g]; ax.scatter(d.top_speed_40,d.game_top_speed,s=16,alpha=.75,color=colr[g],label=g)
ax.set_xlabel('Combine 40-yd peak speed from tracking (yd/s)'); ax.set_ylabel('In-game top speed, 95th pct (yd/s)')
r_all=boot_r(Q.top_speed_40,Q.game_top_speed); ax.set_title(f'Combine top speed shows up on Sundays (all: r={r_all[0]:.2f})')
ax.legend(frameon=False,fontsize=8,ncol=5,loc='upper left')
TS=[]
for g in order:
    d=Q[Q.grp==g]; a=boot_r(d.top_speed_40,d.game_top_speed); b=boot_r(-d.forty,d.game_top_speed); TS.append((g,a,b))
for i,(g,a,b) in enumerate(TS):
    ax2.errorbar(a[0],i-0.12,xerr=[[a[0]-a[1]],[a[2]-a[0]]],fmt='o',color=OK['blue'],capsize=2)
    ax2.errorbar(b[0],i+0.12,xerr=[[b[0]-b[1]],[b[2]-b[0]]],fmt='s',color=OK['grey'],capsize=2)
    ax2.text(1.0,i,f'n={a[3]}',fontsize=8,va='center',ha='right',color=OK['grey'])
ax2.set_yticks(range(len(order))); ax2.set_yticklabels(order); ax2.invert_yaxis(); ax2.axvline(0,color='k',lw=.6)
ax2.set_xlim(-0.2,1.0); ax2.set_xlabel('r with in-game top speed (95% CI), within position')
ax2.plot([],[],'o',color=OK['blue'],label='Tracking peak speed'); ax2.plot([],[],'s',color=OK['grey'],label='Stopwatch 40 (sign flipped)')
ax2.legend(frameon=False,fontsize=8,loc='lower right'); ax2.set_title('Within each group')
plt.tight_layout(); plt.savefig('fig2_top_speed.png',dpi=160); plt.show()
for g,a,b in TS: print(g,'tracking r=%.2f [%.2f,%.2f] n=%d'%a,'| stopwatch r=%.2f [%.2f,%.2f]'%b[:3])
''')
md("""## 4b. Defensive backs: the same three checks
Cornerbacks and safeties are measured on the same pass plays, from the snap to the throw, with the same `move_traits` code. Combine side = DB position drills (drill-adjusted). The value check uses every pass-defence outcome column available in `player_play`.""")
code(r'''
DF=pd.concat(DF).sort_values(['game_id','play_id','nfl_id','time']); rows=[]
for (gid,pid,nid),g in DF.groupby(['game_id','play_id','nfl_id'],sort=False):
    ev=g.event.values; sn=np.where(ev=='ball_snap')[0]
    if not len(sn): continue
    a=sn[0]; pf=np.where(np.isin(ev,['pass_forward','pass_shovel','qb_sack','qb_strip_sack']))[0]; pf=pf[pf>a]
    b=pf[0]+1 if len(pf) else min(len(g),a+40)
    m=move_traits(g.x.values[a:b],g.y.values[a:b],g.s.values[a:b])
    if m: m.update(game_id=gid,play_id=pid,nfl_id=nid); rows.append(m)
GD=pd.DataFrame(rows); print(len(GD),'DB coverage snaps with traits,',GD.nfl_id.nunique(),'DBs')
cdb=C[C.drill_type=='SKILL_DRILLS_DB'].groupby('nfl_id')[[t+'_adj' for t in TRAITS]].mean(); cdb.columns=TRAITS
gd=GD.groupby('nfl_id')[TRAITS].mean(); gd['n']=GD.groupby('nfl_id').size(); gd=gd[gd.n>=30]
cand=[c for c in pp.columns if any(k in c.lower() for k in ['defens','intercept','break','target','tackle','coverage_resp','yards_allowed','catch_allowed'])]
print('player_play columns considered for DB value:',cand)
print('all player_play columns:',list(pp.columns))
dbp=pp[pp.nfl_id.isin(DBS)].merge(GD[['game_id','play_id','nfl_id']],on=['game_id','play_id','nfl_id'])
OUTS={}
for c in cand:
    v=pd.to_numeric(dbp[c].replace({'Y':1,'N':0,True:1,False:0}),errors='coerce')
    if v.notna().sum()<500 or v.nunique()<2: continue
    dbp['_v']=v.fillna(0) if v.isna().mean()>0.5 else v
    rl=sb_rel(dbp,'_v',30); per=dbp.groupby('nfl_id')['_v'].mean().reindex(gd.index)
    OUTS[c]=per; print(f'  {c}: mean {dbp._v.mean():.3f}, split-half reliability {rl:.2f}')
DBT=[]
for t in TRAITS:
    a=f40.top_speed_40 if t=='top_speed' else cdb[t]
    b=GV.game_top_speed[GV.game_plays>=50].reindex(gd.index) if t=='top_speed' else gd[t]
    r,lo,hi,n=boot_r(a,b); row=dict(trait=t,transfer=r,t_lo=lo,t_hi=hi,n=n,game_rel=sb_rel(GD,t,30))
    for c,per in OUTS.items():
        vv=boot_r(b,per); row['value_'+c]=vv[0]; row['vlo_'+c]=vv[1]; row['vhi_'+c]=vv[2]
    DBT.append(row)
DBT=pd.DataFrame(DBT).set_index('trait'); print(DBT.round(2).T.to_string())
''')
md("## 4c. Per-player export (for the writeup's scatter)\nOne row per rookie with 50+ game plays: position group, Combine 40-yd peak speed from tracking, in-game top speed. No names.")
code(r'''
Qx=pd.DataFrame({'grp':grp}).join(f40).join(GV); Qx=Qx[Qx.game_plays>=50].dropna(subset=['top_speed_40','game_top_speed','grp'])
Qx=Qx[Qx.grp.isin(['WR','TE','DB','DL/EDGE','OL'])]
print('PAIRS_BEGIN'); print(';'.join(f"{g},{a:.2f},{b:.2f}" for g,a,b in zip(Qx.grp,Qx.top_speed_40,Qx.game_top_speed))); print('PAIRS_END')
''')
md("## 5. Does it matter? Pass rushers\nOutcome: **pressure rate** on pass-rush snaps (snaps with a recorded get-off), rookies with 50+ rushes. Get-off time is the most stable in-game trait in the data, but it is mostly explained by body weight and interior-vs-edge role, so every Combine number is judged by its **partial correlation after controlling for weight and role**.")
code(r'''
rush=pp[pp.player_get_off.notna()].copy(); rush['pressure']=rush.time_to_pressure.notna().astype(float)
print('get-off reliability',round(sb_rel(rush,'player_get_off',20),2),'| pressure reliability',round(sb_rel(rush,'pressure',20),2))
DLo=rush.groupby('nfl_id').agg(getoff=('player_get_off','median'),press=('pressure','mean'),n=('pressure','size'))
cdl=C[C.drill_type=='SKILL_DRILLS_DL'].groupby('nfl_id')[[t+'_adj' for t in TRAITS]].mean().add_prefix('dl_')
f40b=C[C.family=='40-yard dash'].copy()
DL=DLo[DLo.n>=50].join(P).join(cdl).join(pos.rename('pos')); DL=DL[DL.grp=='DL/EDGE']; DL['interior']=DL.pos.isin(['DT','NT']).astype(int)
def partial(x,yv,d,ctrl=('combine_weight','interior'),B=1000):
    d=d[[x,yv,*ctrl]].dropna(); n=len(d); f='+'.join(ctrl)
    rx=smf.ols(f'{x}~{f}',d).fit().resid.values; ry=smf.ols(f'{yv}~{f}',d).fit().resid.values
    r=np.corrcoef(rx,ry)[0,1]; bs=[np.corrcoef(rx[i],ry[i])[0,1] for i in (rng.integers(0,n,n) for _ in range(B))]
    return r,np.percentile(bs,2.5),np.percentile(bs,97.5),n
CAND=[('ten_yd_split','10-yd split (stopwatch)',-1),('forty','40 time (stopwatch)',-1),('broad_jump','Broad jump',1),('vertical','Vertical',1),('three_cone','3-cone (stopwatch)',-1),
      ('burst_40','40 first-second burst (tracking)',1),('top_speed_40','40 peak speed (tracking)',1),('dl_burst_adj','DL drill burst (tracking)',1),('dl_top_speed_adj','DL drill top speed (tracking)',1),('dl_break_decel_adj','DL drill decel (tracking)',1),('dl_reaccel_adj','DL drill re-accel (tracking)',1)]
PR=pd.DataFrame([dict(var=v,label=l,raw=sgn*boot_r(DL[v],DL.press)[0],**dict(zip(['r','lo','hi','n'],[sgn*q if k<3 else q for k,q in enumerate(partial(v,'press',DL))]))) for v,l,sgn in CAND])
PR.loc[PR.lo>PR.hi,['lo','hi']]=PR.loc[PR.lo>PR.hi,['hi','lo']].values
print(PR.round(2).to_string())
''')
md("### Figure 3 — Once size and role are removed, Combine numbers say little about who gets home")
code(r'''
d=PR.sort_values('r'); fig,ax=plt.subplots(figsize=(8.5,4.6))
yy=np.arange(len(d)); trk=d.label.str.contains('tracking')
ax.hlines(yy,d.lo,d.hi,color=np.where(trk,OK['blue'],OK['grey']),lw=2)
ax.scatter(d.r,yy,color=np.where(trk,OK['blue'],OK['grey']),zorder=3,s=36,label='after weight + role')
ax.scatter(d.raw,yy,facecolors='none',edgecolors=OK['red'],zorder=3,s=36,label='raw (no controls)')
ax.axvline(0,color='k',lw=.6); ax.set_yticks(yy); ax.set_yticklabels(d.label)
ax.set_xlabel('Correlation with rookie pressure rate (sign: higher = better athlete)')
ax.set_title('Raw links shrink toward zero once weight and DT/edge role are controlled')
ax.legend(frameon=False,fontsize=8,loc='lower right'); plt.tight_layout(); plt.savefig('fig3_pass_rush.png',dpi=160); plt.show()
def cv(cols,yv,d,reps=20):
    d=d[cols+[yv]].dropna(); Xv=d[cols].values; Y=d[yv].values; pr=np.zeros(len(d))
    for rep in range(reps):
        for tr,te in KFold(5,shuffle=True,random_state=rep).split(Xv): pr[te]+=LinearRegression().fit(Xv[tr],Y[tr]).predict(Xv[te])/reps
    return 1-((Y-pr)**2).sum()/((Y-Y.mean())**2).sum()
S=DL.dropna(subset=['ten_yd_split','burst_40','dl_top_speed_adj','press','combine_weight'])
base=['combine_weight','interior']
CVT=pd.DataFrame({'model':['Weight + role','+ 10-yd split','+ tracking (40 burst, DL top speed)','+ both'],
 'cv_R2':[cv(base,'press',S),cv(base+['ten_yd_split'],'press',S),cv(base+['burst_40','dl_top_speed_adj'],'press',S),cv(base+['ten_yd_split','burst_40','dl_top_speed_adj'],'press',S)]})
print('Same', len(S),'players, 5-fold CV x20, outcome = pressure rate'); print(CVT.round(3).to_string(index=False))
''')
md("## 6. The Signal Audit map\nEach dot is one trait. **x** = how well the Combine reading predicts the same trait in games. **y** = how well the in-game trait relates to the outcome (WR separation over expected on breaking routes). Bubble size = in-game reliability.")
code(r'''
fig,ax=plt.subplots(figsize=(7.5,5.2))
for t,rw in TR.iterrows():
    ax.errorbar(rw.transfer,rw.value,xerr=[[rw.transfer-rw.t_lo],[rw.t_hi-rw.transfer]],yerr=[[rw.value-rw.v_lo],[rw.v_hi-rw.value]],fmt='none',ecolor='#cccccc',lw=1,zorder=1)
    ax.scatter(rw.transfer,rw.value,s=60+500*max(rw.game_rel,0),color=OK['blue'] if t=='top_speed' else OK['orange'],alpha=.85,zorder=2,edgecolor='white')
    ax.annotate(LABEL[t],(rw.transfer,rw.value),xytext=(6,6),textcoords='offset points',fontsize=9)
ax.axhline(0,color='k',lw=.6); ax.axvline(0,color='k',lw=.6)
ax.set_xlim(-0.6,0.9); ax.set_ylim(-0.5,0.5)
ax.text(0.88,0.47,'travels AND matters',ha='right',va='top',fontsize=8,color=OK['grey'])
ax.text(0.88,-0.47,'travels, little value',ha='right',va='bottom',fontsize=8,color=OK['grey'])
ax.text(-0.58,0.47,'does not travel',ha='left',va='top',fontsize=8,color=OK['grey'])
ax.set_xlabel('TRAVELS: r(Combine trait, same trait in games)'); ax.set_ylabel('MATTERS: r(in-game trait, WR separation over expected)')
ax.set_title('WR Signal Audit: only top speed clearly travels'); plt.tight_layout(); plt.savefig('fig4_audit_map.png',dpi=160); plt.show()
''')
md("## 7. Scout's cheat sheet (auto-generated)")
code(r'''
rows=[]
for t,rw in TR.iterrows():
    rel=REL.loc[t,'WR route drills'] if t not in('top_speed','burst') else REL.loc[t,'40-yard dash']
    st='yes' if rel>=0.7 else ('partly' if rel>=0.4 else 'no')
    tv='yes' if rw.t_lo>0 else 'no'; mt='yes' if rw.v_lo>0 else 'no'
    verdict='Use it' if (st!='no' and tv=='yes') else 'Do not lean on it'
    rows.append([LABEL[t]+' (WR)',f'{rel:.2f}',f'{rw.transfer:+.2f} [{rw.t_lo:+.2f},{rw.t_hi:+.2f}]',f'{rw.value:+.2f}',verdict])
CS=pd.DataFrame(rows,columns=['Trait','Combine reliability','Travels (r, 95% CI)','Matters (r with SOE)','Verdict'])
CS.to_csv('cheat_sheet.csv',index=False); print(CS.to_string(index=False)); print('total runtime',round(time.time()-T0),'s')
''')
nb={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":5}
json.dump(nb,open('bdb2027_signal_audit.ipynb','w'),indent=1)
# also a flat script for syntax check
open('flat.py','w').write("\n\n".join(c["source"] for c in cells if c["cell_type"]=="code"))
