"""Evaluate saved pipelines. Threshold selection and ranking never use the test set."""
from train import ROOT,DATA,EXP,JOBS
from search import prepare, SEED, FOLDS
import os,json,hashlib,joblib,mlflow,sys,tempfile
import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import (roc_auc_score,accuracy_score,precision_score,recall_score,f1_score,
    balanced_accuracy_score,confusion_matrix,average_precision_score,precision_recall_curve,
    roc_curve,classification_report,brier_score_loss)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from mlflow.models import infer_signature
import mlflow.sklearn

def metrics(y,p,cut=.5):
    # p is the probability of nonpayment. The threshold is inclusive.
    label=(p<cut).astype(int)
    caught,missed,false_alarm,correct_paid=confusion_matrix(y,label,labels=[0,1]).ravel()
    return dict(auc=roc_auc_score(1-y,p),accuracy=accuracy_score(y,label),
        balanced_accuracy=balanced_accuracy_score(y,label),ap_unpaid=average_precision_score(1-y,p),
        precision_unpaid=precision_score(y,label,pos_label=0,zero_division=0),
        recall_unpaid=recall_score(y,label,pos_label=0,zero_division=0),
        f1_unpaid=f1_score(y,label,pos_label=0,zero_division=0),
        recall_paid=recall_score(y,label,pos_label=1,zero_division=0),
        brier=brier_score_loss(1-y,p),caught=int(caught),missed=int(missed),
        false_alarms=int(false_alarm),correct_paid=int(correct_paid))

def export_model(m,X):
    # Store a complete MLflow Model as a normal run artifact for portability.
    with tempfile.TemporaryDirectory() as tmp:
        target=Path(tmp)/'model'
        mlflow.sklearn.save_model(m,str(target),serialization_format='cloudpickle',
            signature=infer_signature(X.iloc[:5],m.predict(X.iloc[:5])),
            pip_requirements=Path('requirements.txt').read_text().splitlines(),
            metadata={'target':'paid_next_month','class_0':'unpaid','class_1':'paid'})
        mlflow.log_artifacts(str(target),'model')

def evaluate(temp):
    mlflow.set_tracking_uri((ROOT/'MLRuns').as_uri())
    mlflow.set_experiment(EXP)
    Xtr,Xte,ytr,yte,cv=prepare(DATA)
    records=sorted(json.loads((temp/'runs.json').read_text()),key=lambda row:-row['cv_auc'])
    assert len(records)==11
    best=records[0]['algorithm']
    winner=joblib.load(temp/(best+'.joblib'))
    out=temp/'results'
    out.mkdir(exist_ok=True)
    # Choose the secondary operating point on out-of-fold training probabilities.
    oof=cross_val_predict(winner,Xtr,ytr,cv=cv,n_jobs=JOBS,method='predict_proba')[:,0]
    precision,recall,thresholds=precision_recall_curve(1-ytr,oof)
    f=2*precision*recall/np.maximum(precision+recall,1e-12)
    idx=np.argmax(f[:-1])
    cut=float(thresholds[idx])
    pd.DataFrame({'threshold_unpaid':thresholds,'precision':precision[:-1],'recall':recall[:-1],
                  'f1_unpaid':f[:-1]}).to_csv(out/'oof_thresholds.csv',index=False)
    split=pd.DataFrame({'paid_next_month':pd.concat([ytr,yte]),'split':['train']*len(ytr)+['test']*len(yte)})
    split['cv_validation_fold']=pd.Series(pd.NA,index=split.index,dtype='Int64')
    for i,(_,valid) in enumerate(cv,1):
        split.loc[Xtr.index[valid],'cv_validation_fold']=i
    split.loc[Xtr.index,'oof_p_unpaid_winner']=oof
    split.sort_index().to_csv(out/'split.csv')
    rows=[]
    predictions=yte.to_frame()
    for rank,rec in enumerate(records,1):
        name=rec['algorithm']
        print('Evaluating',name,flush=True)
        model=joblib.load(temp/(name+'.joblib'))
        assert list(model.classes_)==[0,1]
        prob=model.predict_proba(Xte)[:,0]
        predictions[name]=prob
        scores={'test_'+k:v for k,v in metrics(yte,prob).items()}
        scores.update({'train_'+k:v for k,v in metrics(ytr,model.predict_proba(Xtr)[:,0]).items()})
        rows.append(dict(rank=rank,**rec,**scores))
        with mlflow.start_run(run_id=rec['run_id']):
            mlflow.set_tags({'selected':str(rank==1),'rank_by_cv':str(rank)})
            mlflow.log_metrics(dict(cv_rank=rank,**scores))
            mlflow.log_dict(classification_report(yte,(prob<.5).astype(int),labels=[0,1],
                       target_names=['0 unpaid','1 paid'],output_dict=True,zero_division=0),'test/classification.json')
            mlflow.log_dict({'order':['0 unpaid','1 paid'],'rows':'actual','columns':'predicted',
                       'matrix':confusion_matrix(yte,(prob<.5).astype(int)).tolist()},'test/confusion.json')
            export_model(model,Xtr)
    table=pd.DataFrame(rows)
    table.to_csv(out/'leaderboard.csv',index=False)
    predictions.to_csv(out/'test_probabilities_unpaid.csv')
    p=predictions[best].to_numpy()
    pd.DataFrame({'actual_paid':yte,'prob_unpaid':p,'prob_paid':1-p,'predicted_paid':(p<.5).astype(int),
                  'predicted_paid_oof_threshold':(p<cut).astype(int)}).to_csv(out/'winner_predictions.csv')
    comparison=pd.DataFrame([dict(rule=label,threshold_unpaid=t,**metrics(yte,probs,t)) for label,t,probs in [
        ('Always paid (constant training prevalence)',.5,np.full(len(yte),1-ytr.mean())),
        ('Standard',.5,p),('Max F1 unpaid (training OOF)',cut,p)]])
    comparison.to_csv(out/'threshold_comparison.csv',index=False)
    print(table[['algorithm','cv_auc','test_auc','test_accuracy','test_recall_unpaid']].to_string(index=False))
    print(comparison.to_string(index=False))
    charts(table,comparison,yte,p,out)
    from uncertainty import compare
    runner_up=records[1]['algorithm']
    intervals=compare(1-yte.to_numpy(),p,predictions[runner_up].to_numpy())
    summary=dict(runner_up=runner_up,**intervals,selected=best,selection='Mean ROC AUC, 5-fold stratified training CV',
        source_target='default.payment.next.month',model_target='paid_next_month = 1 - default.payment.next.month',
        classes={'0':'unpaid / default','1':'paid / no default'},rows=len(split),features=Xtr.shape[1],
        seed=SEED,train=len(ytr),test=len(yte),train_unpaid=int((1-ytr).sum()),test_unpaid=int((1-yte).sum()),
        data_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),python=sys.version,model_run_id=records[0]['run_id'],
        algorithms=len(table),grid_candidates=int(table.candidates.sum()),cv_fits=int(table.candidates.sum()*FOLDS),
        oof_threshold_unpaid=cut,oof_f1_unpaid=float(f[idx]),default_threshold_unpaid=.5)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    from report import build
    build(out)
    with mlflow.start_run(run_name='00 - Summary and winner',tags={'stage':'summary','batch':temp.name}) as run:
        mlflow.log_params(summary)
        mlflow.log_metrics({**intervals,'winner_cv_auc':records[0]['cv_auc'],**{'standard_'+k:v for k,v in metrics(yte,p).items()},
                            **{'adjusted_'+k:v for k,v in metrics(yte,p,cut).items()}})
        mlflow.log_artifacts(str(out),'results')
        for file in ['train.py','search.py','finish.py','requirements.txt','start_ui.py','predict.py','template.html','report.py','uncertainty.py','README-fa.md']:
            if Path(file).is_file():
                mlflow.log_artifact(file,'code')
        mlflow.log_artifact(str(DATA),'data')
        print('Summary run',run.info.run_id)
    print('Completed',flush=True)

def charts(table,comp,y,p,out):
    blue,teal,gray='#193754','#00786B','#50657B'
    plt.rcParams.update({'text.color':blue,'axes.labelcolor':blue,'axes.titleweight':'bold',
                        'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(10.5,6.1),layout='constrained')
    names=[n.replace('Classifier','') for n in table.algorithm]
    pos=np.arange(len(names))
    ax.errorbar(table.cv_auc,pos,xerr=table.cv_auc_std,fmt='o',color=teal,capsize=3,
                label='Training CV mean ± 1 fold SD',zorder=3)
    ax.scatter(table.test_auc,pos,marker='D',s=30,color=blue,label='Holdout ROC AUC',zorder=4)
    ax.set_yticks(pos,names)
    ax.invert_yaxis()
    ax.grid(axis='both',color='#E1E9EB',lw=.8)
    ax.set_xlabel('ROC AUC')
    ax.set_title('Next-month payment     /     Ranked by training CV',loc='left',pad=18,fontsize=15)
    ax.legend(loc='lower left',bbox_to_anchor=(0,1.08),ncol=2,frameon=False)
    ax.get_yticklabels()[0].set_color(teal)
    ax.get_yticklabels()[0].set_weight('bold')
    fig.savefig(out/'ranking.png',dpi=155);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4.6),layout='constrained')
    for ax,(_,row) in zip(axes,comp.iloc[1:].iterrows()):
        mat=np.array([[row.caught,row.missed],[row.false_alarms,row.correct_paid]],int)
        ratio=mat/mat.sum(axis=1,keepdims=True)
        ax.imshow(ratio,cmap='Blues',vmin=0,vmax=1)
        for (i,j),v in np.ndenumerate(mat):
            ax.text(j,i,f'{v:,}\n{ratio[i,j]:.1%}',ha='center',va='center',fontsize=14,
                    color='white' if ratio[i,j]>.57 else blue)
        ax.set_xticks([0,1],['Unpaid (0)','Paid (1)'])
        ax.set_yticks([0,1],['Unpaid (0)','Paid (1)'])
        ax.set(xlabel='Predicted',ylabel='Actual')
        ax.set_title(f'P(unpaid) ≥ {row.threshold_unpaid:.4f}',pad=12)
    fig.suptitle(table.algorithm.iloc[0]+'   /   Held-out customers',weight='bold',fontsize=15)
    fig.savefig(out/'confusion.png',dpi=155);plt.close(fig)
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10,4.4),layout='constrained')
    fp,tp,_=roc_curve(1-y,p)
    pr,rc,_=precision_recall_curve(1-y,p)
    ax.plot(fp,tp,color=teal,lw=2);ax.plot([0,1],[0,1],ls='--',color=gray)
    ax.set(xlabel='False positive rate',ylabel='True positive rate',title=f'ROC AUC  {roc_auc_score(1-y,p):.4f}')
    bx.plot(rc,pr,color=teal,lw=2);bx.axhline((1-y).mean(),ls='--',color=gray)
    bx.set(xlabel='Recall',ylabel='Precision',title=f'Average precision  {average_precision_score(1-y,p):.4f}')
    for a in [ax,bx]:
        a.set(xlim=(0,1),ylim=(0,1.01))
        a.grid(alpha=.2)
    fig.suptitle('Nonpayment as event   /   Holdout',fontsize=14,weight='bold')
    fig.savefig(out/'curves.png',dpi=155);plt.close(fig)

if __name__=='__main__':
    evaluate(Path(sys.argv[1]))
