"""Select boosters on training-teacher validation; evaluate Grok/expert holdouts."""
import collections
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
import joblib
import numpy as np
from rdkit import Chem,DataStructs
from rdkit.ML.Cluster import Butina
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder
from threadpoolctl import threadpool_limits
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from features import MORGAN,featurize,predict

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/polymer_fewshot'))
from experiment import KEYS,OPTIONS,dump
from ordinal_report import ORDINAL,ordinal_scores


def latest(path):
    result={}
    for row in map(json.loads,path.read_text().splitlines()):
        if row.get('prediction'):result[row['id']]=row
    return result


def score(gold,preds):
    questions={}
    for index,key in enumerate(KEYS):
        pairs=[(g[index],p[index]) for g,p in zip(gold,preds) if g[index] is not None]
        y=np.array([a for a,b in pairs],dtype=int);p=np.array([b for a,b in pairs],dtype=int)
        entry={'n':len(pairs),'accuracy':float(np.mean(y==p)),
               'macro_f1':float(f1_score(y,p,labels=np.unique(y),average='macro',zero_division=0))}
        if key in ORDINAL:entry.update(ordinal_scores(pairs,ORDINAL[key]))
        questions[key]=entry
    return {'mean_exact_5q':float(np.mean([q['accuracy'] for q in questions.values()])),
            'mean_within1_ordinal_4q':float(np.mean([q['within_1'] for k,q in questions.items() if k in ORDINAL])),
            'mean_within2_ordinal_4q':float(np.mean([q['within_2'] for k,q in questions.items() if k in ORDINAL])),
            'mean_macro_f1_5q':float(np.mean([q['macro_f1'] for q in questions.values()])),
            'questions':questions}


def create_model(name):
    balanced=name.endswith('_balanced')
    common={'random_state':42,'n_jobs':4}
    if name.startswith('catboost'):
        return CatBoostClassifier(iterations=300,depth=5,learning_rate=.06,verbose=False,
            random_seed=42,thread_count=4,allow_writing_files=False,
            auto_class_weights='Balanced' if balanced else None)
    if name.startswith('xgboost'):
        return XGBClassifier(n_estimators=300,max_depth=4,learning_rate=.06,
            subsample=.85,colsample_bytree=.75,eval_metric='mlogloss',tree_method='hist',**common)
    if name.startswith('lightgbm'):
        return LGBMClassifier(n_estimators=350,max_depth=5,num_leaves=24,learning_rate=.05,
            colsample_bytree=.75,reg_lambda=1.,verbosity=-1,
            class_weight='balanced' if balanced else None,**common)
    return ExtraTreesClassifier(n_estimators=200,max_depth=12,max_leaf_nodes=128,
        min_samples_leaf=3,class_weight='balanced',**common)


def fit(name,X,y):
    heads=[];encoders=[]
    for column,key in enumerate(KEYS):
        encoder=LabelEncoder().fit(y[:,column]);target=encoder.transform(y[:,column])
        model=create_model(name) if len(encoder.classes_)>1 else DummyClassifier(strategy='most_frequent')
        kwargs={}
        if name=='xgboost_balanced' and len(encoder.classes_)>1:
            counts=np.bincount(target);kwargs['sample_weight']=len(target)/(len(counts)*counts[target])
        model.fit(X,target,**kwargs)
        heads.append(model);encoders.append(encoder)
        print('fitted',name,key,flush=True)
    return {'heads':heads,'encoders':encoders}


def grouped_split(rows):
    fps=[MORGAN.GetFingerprint(Chem.MolFromSmiles(r['smiles'])) for r in rows]
    distances=[]
    for i in range(1,len(fps)):distances.extend(1-v for v in DataStructs.BulkTanimotoSimilarity(fps[i],fps[:i]))
    clusters=Butina.ClusterData(distances,len(fps),.20,isDistData=True,reordering=True)
    groups=np.empty(len(fps),dtype=int)
    for group,indices in enumerate(clusters):groups[list(indices)]=group
    tr,va=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(groups,groups=groups))
    # Butina clusters alone do not guarantee every high-similarity pair stays together.
    validation_fps=[fps[i] for i in va]
    tr=np.array([i for i in tr if max(DataStructs.BulkTanimotoSimilarity(fps[i],validation_fps))<.90])
    return tr,va,len(clusters)


def main():
    out=HERE/'results';out.mkdir(exist_ok=True)
    manifest=json.loads((HERE/'data/manifest.json').read_text())
    human=json.loads((HERE/'data/human_manifest.json').read_text())
    annotations={**latest(HERE/'labels/qwen_train.jsonl'),**latest(HERE/'labels/grok_test.jsonl')}
    rows=[r|{'prediction':annotations[r['id']]['prediction'],'teacher':annotations[r['id']]['teacher']} for r in manifest['structures']]
    if len(rows)!=2000:raise ValueError('Need the complete label set')
    train_rows=[r for r in rows if r['partition']=='qwen_train']
    test_rows=[r for r in rows if r['partition']=='grok_test']
    print('Computing CPU features for 2000 structures and human holdout',flush=True)
    cached=HERE/'data/features.npz'
    smiles=[r['smiles'] for r in train_rows+test_rows+human['test']]
    if cached.exists():
        cache=np.load(cached);X=cache['X'];names=cache['names'].tolist()
        if cache['smiles'].tolist()!=smiles:raise ValueError('Feature cache row mismatch')
    else:
        X,names=featurize(smiles)
        np.savez_compressed(cached,X=X,names=names,smiles=smiles)
    train_X=X[:1800];test_X=X[1800:2000];human_X=X[2000:]
    y=np.array([[r['prediction'][k] for k in KEYS] for r in train_rows],dtype=int)
    grok_y=np.array([[r['prediction'][k] for k in KEYS] for r in test_rows],dtype=int)
    human_y=np.array([[r['labels'][k] for k in KEYS] for r in human['test']],dtype=object)
    tr,va,cluster_count=grouped_split(train_rows)
    dump(out/'split.json',{'train_ids':[train_rows[i]['id'] for i in tr],
        'validation_ids':[train_rows[i]['id'] for i in va],
        'grok_holdout_ids':[r['id'] for r in test_rows],
        'similarity_cluster_count':cluster_count,'validation_similarity_limit':.90,
        'human_holdout_n':len(human['test']),'selection_metric':'validation mean exact match over five questions'})
    print('Internal grouped split',len(tr),len(va),'Grok test',len(test_rows),flush=True)
    baseline=np.array([collections.Counter(y[tr,i]).most_common(1)[0][0] for i in range(5)])
    candidates=['catboost','catboost_balanced','xgboost','xgboost_balanced',
                'lightgbm','lightgbm_balanced','extratrees']
    validation=[];best=None;best_result=None
    for name in candidates:
        start=time.monotonic();bundle=fit(name,train_X[tr],y[tr]);preds=predict(bundle,train_X[va])
        result={'model':name,'fit_seconds':time.monotonic()-start,**score(y[va],preds)}
        validation.append(result);dump(out/'validation_comparison.json',validation)
        print('VALIDATION',name,result['mean_exact_5q'],result['mean_within1_ordinal_4q'],flush=True)
        if best_result is None or result['mean_exact_5q']>best_result['mean_exact_5q']:
            best=name;best_result=result
    print('Selected on training-teacher validation:',best,'refitting all 1800',flush=True)
    bundle=fit(best,train_X,y)
    bundle.update(model_name=best,feature_names=names,questions=KEYS,options=OPTIONS,
        teachers=manifest['teacher_settings'],feature_version='rdkit_descriptors_polymer_morgan2048_maccs167',
        training_teacher_counts=dict(collections.Counter(r['teacher'] for r in train_rows)),
        training_ids=[r['id'] for r in train_rows],selection='Training-teacher internal validation only; independent Grok/human holdouts never used for selection')
    model_path=out/'student.joblib'
    joblib.dump(bundle,model_path,compress=3)
    reloaded=joblib.load(model_path)
    np.testing.assert_array_equal(predict(bundle,test_X[:10]),predict(reloaded,test_X[:10]))
    test_preds=predict(reloaded,test_X);human_preds=predict(reloaded,human_X)
    with (out/'grok_holdout_predictions.csv').open('w',newline='') as f:
        columns=['id','smiles','source']+['grok_'+k for k in KEYS]+['student_'+k for k in KEYS]
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader()
        for r,p in zip(test_rows,test_preds):
            w.writerow({k:r[k] for k in ['id','smiles','source']}|{'grok_'+k:r['prediction'][k] for k in KEYS}|{'student_'+k:int(v) for k,v in zip(KEYS,p)})
    dump(out/'human_holdout_predictions.json',[{'id':r['id'],'smiles':r['smiles'],'gold':r['labels'],
        'prediction':dict(zip(KEYS,map(int,p)))} for r,p in zip(human['test'],human_preds)])
    start=time.perf_counter();latency_X,_=featurize([r['smiles'] for r in test_rows[:50]]);predict(reloaded,latency_X)
    latency=1000*(time.perf_counter()-start)/50
    stats={'selected_model':best,'feature_count':len(names),'model_bytes':model_path.stat().st_size,
        'training_teacher_counts':bundle['training_teacher_counts'],
        'batch_average_ms_per_structure_including_features':latency,
        'teacher_internal_validation':best_result,'grok_independent_holdout':score(grok_y,test_preds),
        'human_expert_holdout':score(human_y,human_preds),
        'majority_baseline':{'teacher_validation':score(y[va],np.tile(baseline,(len(va),1))),
            'grok_holdout':score(grok_y,np.tile(baseline,(200,1))),
            'human_holdout':score(human_y,np.tile(baseline,(len(human_y),1)))},
        'label_distribution':{part:{k:dict(collections.Counter(r['prediction'][k] for r in rows if r['partition']==part)) for k in KEYS}
                              for part in ['qwen_train','grok_test']},
        'notes':['Agreement with Grok is teacher agreement, not experimentally verified synthetic feasibility.',
                 'Human benchmark is small and was used earlier to assess teachers; it is not a fresh scientific test.',
                 'The 200 Grok labels are held out; no Grok label was used to train or select the student.',
                 'Batch latency includes descriptors and inference; no network, GPU or LLM required.']}
    dump(out/'metrics.json',stats)
    text=['# Дистилляция оценок полимеров','',f'Выбрана модель: **{best}**, пять классификаторов.',
          f'Обучение: 1800 смешанных меток {bundle["training_teacher_counts"]}; независимый тест: 200 Grok-меток; экспертный тест: {len(human_y)} структур.',
          f'Размер: {stats["model_bytes"]/1024/1024:.2f} MiB. Среднее время в батче, включая признаки: {latency:.1f} мс/структуру.','',
          '| Проверка | Exact, 5 вопросов | ±1, вопросы 1–4 | Majority exact |',
          '|---|---:|---:|---:|']
    for key,label,baseline_key in [('teacher_internal_validation','Валидация обучающих учителей','teacher_validation'),
        ('grok_independent_holdout','Независимый Grok','grok_holdout'),('human_expert_holdout','Эксперты','human_holdout')]:
        s=stats[key];b=stats['majority_baseline'][baseline_key]
        text.append(f'| {label} | {s["mean_exact_5q"]:.1%} | {s["mean_within1_ordinal_4q"]:.1%} | {b["mean_exact_5q"]:.1%} |')
    text+=['','Выбор модели сделан только по внутренней валидации обучающих учителей. Тест Grok и экспертные ответы не участвовали в обучении или выборе.',
           'Совпадение с Grok означает воспроизведение оценок учителя. Экспертный тест мал и ранее использовался для оценки LLM.',
           'Подробные результаты: metrics.json, validation_comparison.json и CSV предсказаний.']
    (out/'REPORT.md').write_text('\n'.join(text)+'\n')
    package=out/'cpu_package';package.mkdir(exist_ok=True)
    shutil.copy2(model_path,package/'student.joblib')
    shutil.copy2(ROOT/'src/polymer_features.py',package/'polymer_features.py')
    feature_text=(HERE/'features.py').read_text().replace('from src.polymer_features import compute_polymer_features','from polymer_features import compute_polymer_features')
    (package/'features.py').write_text(feature_text)
    shutil.copy2(HERE/'predict.py',package/'predict.py')
    # Standalone package keeps the model next to the inference program.
    prediction_text=(package/'predict.py').read_text().replace("parent/'results/student.joblib'","parent/'student.joblib'")
    (package/'predict.py').write_text(prediction_text)
    runtime=['numpy','rdkit','scikit-learn','joblib']
    if best.startswith('catboost'):runtime.append('catboost')
    elif best.startswith('xgboost'):runtime.append('xgboost')
    elif best.startswith('lightgbm'):runtime.append('lightgbm')
    (package/'requirements.txt').write_text('\n'.join(runtime)+'\n')
    (package/'README.md').write_text('Install requirements.txt, then run: python predict.py --smiles "*CC*"\nCPU inference; five teacher-derived categories, not experimental validation.\n')
    smoke=subprocess.run([sys.executable,str(package/'predict.py'),'--smiles',test_rows[0]['smiles']],
                         cwd=package,capture_output=True,text=True,check=True)
    standalone=json.loads(smoke.stdout.strip().splitlines()[-1])
    if standalone['prediction']!=dict(zip(KEYS,map(int,test_preds[0]))):
        raise ValueError('Standalone inference mismatch')
    shutil.make_archive(str(out/'polymer_cpu_model'),'zip',package)
    print('DISTILLATION_COMPLETE',json.dumps({k:v for k,v in stats.items() if k not in ['label_distribution','teacher_internal_validation']},ensure_ascii=False),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
