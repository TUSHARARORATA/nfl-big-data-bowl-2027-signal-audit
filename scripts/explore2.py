import pandas as pd, numpy as np
pd.set_option('display.width',250,'display.max_rows',200,'display.max_columns',40)
D='/kaggle/input/competitions/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027/'
pl=pd.read_csv(D+'players.csv'); pos=pl.set_index('nfl_id').nfl_position
pp=pd.read_csv(D+'player_play.csv',low_memory=False)
pp['pos']=pp.nfl_id.map(pos)
w=pp[pp.pos=='WR']
print('WR rows',len(w),'players',w.nfl_id.nunique())
print('route_ran notna',w.route_ran.notna().sum(),'sep notna',w.separation_at_pass_forward.notna().sum(),'targets',w.target.sum())
print(w.route_ran.value_counts().head(15).to_dict())
r=w[w.route_ran.notna()]
print('routes/player quantiles',r.groupby('nfl_id').size().quantile([.1,.25,.5,.75,.9]).round().to_dict())
s=w[w.separation_at_pass_forward.notna()]
print('sep rows by route',s.route_ran.value_counts().head(12).to_dict())
print('sep per player q',s.groupby('nfl_id').size().quantile([.1,.25,.5,.75]).to_dict())
print(s[['separation_at_pass_forward','cushion','target']].describe().round(2).to_string())
print('sep only when targeted?', s.target.mean())
print(pp.columns.tolist())
gt=pd.read_csv(D+'game_tracking_2023.csv',nrows=300000)
print(gt.head(3).to_string()); print(gt.event.value_counts().to_dict())
k=gt.groupby(['game_id','play_id','nfl_id']).size(); print('frames/play',k.describe().round(1).to_dict())
