"""Generate an offline Persian dashboard using only aggregate test results."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

def build(out):
    table=pd.read_csv(out/'leaderboard.csv')
    pred=pd.read_csv(out/'winner_predictions.csv',float_precision='round_trip')
    meta=json.loads((out/'summary.json').read_text())
    y=pred.actual_paid.to_numpy()
    p=pred.prob_unpaid.to_numpy()
    cut=meta['oof_threshold_unpaid']
    counts=[]
    for t in [i/100 for i in range(101)]+[cut]:
        flag=p>=t
        counts.append([int(np.sum(flag & (y==0))),int(np.sum(flag & (y==1)))])
    info=dict(runner=meta['runner_up'],low=meta['difference_lower95'],high=meta['difference_upper95'],
              difference=meta['test_auc_difference'],best=meta['selected'],cut=cut,counts=counts,unpaid=int((1-y).sum()),paid=int(y.sum()),
              rows=table.to_dict(orient='records'),grids=meta['grid_candidates'])
    html=(Path(__file__).parent/'template.html').read_text(encoding='utf-8')
    (out/'CreditCard-Report.html').write_text(html.replace('__INFO__',json.dumps(info,allow_nan=False)),encoding='utf-8')

if __name__=='__main__':
    import sys
    build(Path(sys.argv[1]))
