"""Score a CSV with the trained winning pipeline from a trusted copy of this project."""
from pathlib import Path
import argparse, json, os
import pandas as pd
import numpy as np
import joblib
from search import TARGET

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('csv',type=Path)
    parser.add_argument('--out',type=Path,default=Path('predictions.csv'))
    parser.add_argument('--trust-model',action='store_true',help='Only use with your own trusted model files')
    args=parser.parse_args()
    if not args.trust_model:
        parser.error('This loads a pickled pipeline. Verify its origin first, then use --trust-model.')
    if args.out.exists():
        parser.error('Output exists. Choose a new --out path.')
    root=Path(__file__).resolve().parent
    summary=max((root/'MLRuns').glob('*/*/artifacts/results/summary.json'),key=lambda f:f.stat().st_mtime)
    config=json.loads(summary.read_text())
    folder=summary.parents[3]/config['model_run_id']/'artifacts'/'model'
    model=joblib.load(folder/'model.pkl')
    data=pd.read_csv(args.csv)
    X=data.loc[:,model.feature_names_in_]
    if X.isna().any().any():
        parser.error('Input contains missing features')
    p=model.predict_proba(X)[:,0]
    out=data[['ID']].copy() if 'ID' in data else pd.DataFrame(index=data.index)
    out['prob_unpaid']=p
    out['prob_paid']=1-p
    out['predicted_paid']=(p<.5).astype(int)
    out['predicted_paid_oof_threshold']=(p<config['oof_threshold_unpaid']).astype(int)
    out.to_csv(args.out,index=False)
    print(config['selected'],len(out),'rows ->',args.out)
if __name__=='__main__':
    main()
