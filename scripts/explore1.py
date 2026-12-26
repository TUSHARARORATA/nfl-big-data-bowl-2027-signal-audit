import pandas as pd, numpy as np, os
D='/kaggle/input/nfl-big-data-bowl-2027/'
if not os.path.exists(D):
    D=[os.path.join(r,'') for r,_,f in os.walk('/kaggle/input') if 'players.csv' in f][0]
print('DIR',D)
pl=pd.read_csv(D+'players.csv'); cr=pd.read_csv(D+'combine_results.csv'); cs=pd.read_csv(D+'player_career_successes.csv')
print(pl.shape,cr.shape,cs.shape)
print(pl.nfl_position.value_counts().to_dict())
print(cr.combine_position.value_counts().to_dict())
ct=pd.read_csv(D+'combine_tracking.csv')
print('CT',ct.shape, ct.entity_type.value_counts().to_dict())
g=ct[ct.entity_type=='PLAYER'].groupby(['drill_type','drill_name']).agg(ev=('event_id','nunique'),pl=('nfl_id','nunique'),fr=('x','size'))
pd.set_option('display.width',250,'display.max_rows',300,'display.max_colwidth',60)
print(g.sort_values('ev',ascending=False).to_string())
pos=pl.set_index('nfl_id').nfl_position
ct['pos']=ct.nfl_id.map(pos)
print(ct[ct.entity_type=='PLAYER'].groupby(['drill_type','pos']).nfl_id.nunique().unstack(fill_value=0).to_string())
e=ct[(ct.drill_type=='THREE_CONE_DRILL')&(ct.entity_type=='PLAYER')].event_id.iloc[0]
print(ct[ct.event_id==e][['time','x','y','s','a','dis','dir']].head(80).to_string())
