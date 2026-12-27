"""Model definitions and train-only model selection for credit card payments."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
    GradientBoostingClassifier, HistGradientBoostingClassifier, AdaBoostClassifier)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import make_scorer, recall_score, f1_score

SEED, FOLDS = 42, 5
TARGET = 'default.payment.next.month'
STATUS = ['PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']
DEMOGRAPHIC = ['SEX','EDUCATION','MARRIAGE']
SCORING = {'auc':'roc_auc', 'accuracy':'accuracy', 'balanced':'balanced_accuracy',
           'f1_unpaid':make_scorer(f1_score, pos_label=0, zero_division=0),
           'recall_unpaid':make_scorer(recall_score, pos_label=0, zero_division=0)}

def prepare(path):
    data = pd.read_csv(path, index_col='ID')
    if not data.index.is_unique or data.isna().any().any() or set(data[TARGET]) != {0,1}:
        raise ValueError('Expected unique IDs, complete records and a binary default indicator')
    X = data.drop(columns=[TARGET])
    y = (1-data[TARGET]).rename('paid_next_month')
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    cv = list(StratifiedKFold(FOLDS,shuffle=True,random_state=SEED).split(Xtr,ytr))
    return Xtr,Xte,ytr,yte,cv

def candidates(cols):
    # All transformations are estimated inside each training fold.
    for model, scaled, grid in [
        (HistGradientBoostingClassifier(random_state=SEED,early_stopping=False,max_iter=120),
         False, dict(max_leaf_nodes=[7,15,31], learning_rate=[.04,.08], l2_regularization=[1.,10.])),
        (GradientBoostingClassifier(random_state=SEED,learning_rate=.06,min_samples_leaf=30,max_features=.8),
         False,dict(n_estimators=[80,150],max_depth=[2,3,4])),
        (RandomForestClassifier(n_estimators=140,random_state=SEED,n_jobs=1),
         False,dict(max_depth=[10,None],min_samples_leaf=[5,20],max_features=['sqrt',.5])),
        (ExtraTreesClassifier(n_estimators=140,random_state=SEED,n_jobs=1),
         False,dict(max_depth=[12,None],min_samples_leaf=[3,12],max_features=['sqrt',.5])),
        (AdaBoostClassifier(random_state=SEED),False,dict(n_estimators=[60,120],learning_rate=[.5,1.])),
        (DecisionTreeClassifier(random_state=SEED),False,dict(max_depth=[3,5,8,12],min_samples_leaf=[25,100])),
        (LogisticRegression(max_iter=1500,random_state=SEED),True,
         dict(C=[.01,.1,1.,10.], class_weight=[None,'balanced'])),
        (LinearDiscriminantAnalysis(solver='lsqr'),True,dict(shrinkage=[None,'auto',.01,.1])),
        (GaussianNB(),True,dict(var_smoothing=[1e-5,.001,.01,.1])),
        (MLPClassifier(random_state=SEED,max_iter=150,early_stopping=True,validation_fraction=.15,
                       n_iter_no_change=10), True, dict(hidden_layer_sizes=[(32,),(64,32)],alpha=[.01,1.])),
        (KNeighborsClassifier(algorithm='brute',n_jobs=1),True,
         dict(n_neighbors=[31,101,251],weights=['uniform','distance'])),
    ]:
        cats = DEMOGRAPHIC + (STATUS if scaled else [])
        nums = [c for c in cols if c not in cats]
        prep=ColumnTransformer([('numbers',StandardScaler() if scaled else 'passthrough',nums),
            ('codes',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cats)])
        pipeline=Pipeline([('prep',prep),('clf',model)])
        yield type(model).__name__,pipeline,{'clf__'+key:values for key,values in grid.items()}

def tune(pipe, grid, Xtr, ytr, cv, jobs):
    return GridSearchCV(pipe,grid,scoring=SCORING,refit='auc',cv=cv,
        n_jobs=jobs,pre_dispatch=jobs,error_score='raise',return_train_score=False).fit(Xtr,ytr)
