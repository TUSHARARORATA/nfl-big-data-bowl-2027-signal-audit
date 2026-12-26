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
    print(grp,'attempts',len(F),'players',F.nfl_id.nunique(),'SB reliability',out)
    F.to_csv(f'/kaggle/working/feat_{grp}.csv',index=False)
# 40-yd dash tracking reliability check
f=ct[ct.drill_type=='FORTY_YARD_DASH']; rows=[]
for (ev,pid),g in f.groupby(['event_id','nfl_id']):
    s=g.s.values; ds=np.diff(s,prepend=s[0])*10
    rows.append(dict(nfl_id=pid,vmax=s.max(),acc0=ds[1:10].max(),t_to6=(np.argmax(s>=6)/10 if (s>=6).any() else np.nan),n=len(s)))
F=pd.DataFrame(rows); F['half']=F.groupby('nfl_id').cumcount()%2
print('40 attempts/player',F.groupby('nfl_id').size().value_counts().to_dict())
for c in ['vmax','acc0','t_to6']:
    hh=F.groupby(['nfl_id','half'])[c].mean().unstack().dropna(); print('40',c,round(hh.corr().iloc[0,1],2))
