"""Run from this directory. finish.py evaluates and logs the locked models."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ['MLFLOW_ALLOW_FILE_STORE']='true'
os.environ['MLFLOW_ENABLE_TELEMETRY']='false'
import time, json, joblib, mlflow, hashlib
from pathlib import Path
import pandas as pd
from search import prepare,candidates,tune,SEED,FOLDS,SCORING
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
DATA=Path('UCI_Credit_Card.csv')
JOBS=int(os.getenv('GRID_JOBS','6'))
EXP='Credit Card - GridSearchCV'
def run():
    mlflow.set_tracking_uri((ROOT/'MLRuns').as_uri())
    exp=mlflow.set_experiment(EXP)
    Xtr,Xte,ytr,yte,cv=prepare(DATA)
    batch=time.strftime('%Y%m%d-%H%M%S')
    temp=Path('work')/batch
    temp.mkdir(parents=True)
    records=[]
    for name,pipe,grid in candidates(Xtr.columns):
        print('Training',name,flush=True)
        with mlflow.start_run(run_name=name,tags={'stage':'algorithm','batch':batch}) as run:
            mlflow.log_params(dict(algorithm=name,seed=SEED,folds=FOLDS,train_rows=len(Xtr),
                test_rows=len(Xte),selection_metric='roc_auc',target='paid_next_month',jobs=JOBS))
            mlflow.log_dict(grid,'search/grid.json')
            mlflow.log_text(str(pipe),'search/pipeline.txt')
            start=time.perf_counter()
            result=tune(pipe,grid,Xtr,ytr,cv,JOBS)
            duration=time.perf_counter()-start
            r=pd.DataFrame(result.cv_results_)
            r.to_csv(temp/'cv_results.csv',index=False)
            mlflow.log_artifact(str(temp/'cv_results.csv'),'search')
            best=r.iloc[result.best_index_]
            mlflow.log_params({key.replace('clf__',''):str(value) for key,value in result.best_params_.items()})
            mlflow.log_param('candidates',len(r))
            scores={'cv_'+metric:float(best['mean_test_'+metric]) for metric in SCORING}
            scores.update(cv_auc_std=float(best.std_test_auc),search_seconds=duration)
            mlflow.log_metrics(scores)
            joblib.dump(result.best_estimator_,temp/(name+'.joblib'),compress=3)
            records.append(dict(algorithm=name,run_id=run.info.run_id,**scores,
                candidates=len(r),best_params=str(result.best_params_)))
            (temp/'runs.json').write_text(json.dumps(records,indent=2))
            print(name,scores,flush=True)
            for i,row in r.iterrows():
                with mlflow.start_run(nested=True,run_name=f'{name} - {i+1:02}',tags={'stage':'candidate','batch':batch}):
                    mlflow.log_params({key.replace('clf__',''):str(val) for key,val in row.params.items()})
                    mlflow.log_metrics({key:float(v) for key,v in row.items() if key.startswith(('mean_','std_','rank_','split'))})
    print('Selection locked:',max(records,key=lambda item:item['cv_auc'])['algorithm'],flush=True)
    from finish import evaluate
    evaluate(temp)
if __name__=='__main__':
    run()
