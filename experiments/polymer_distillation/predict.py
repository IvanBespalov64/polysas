"""Predict all five original questionnaire categories locally on CPU."""
import argparse
import json
from pathlib import Path
import joblib
from features import featurize,predict

parser=argparse.ArgumentParser()
parser.add_argument('--model',default=str(Path(__file__).resolve().parent/'results/student.joblib'))
parser.add_argument('--smiles',action='append',required=True)
args=parser.parse_args()
bundle=joblib.load(args.model)
X,names=featurize(args.smiles)
if names!=bundle['feature_names']:raise ValueError('Feature names/version mismatch')
preds=predict(bundle,X)
for smiles,p in zip(args.smiles,preds):
    codes=dict(zip(bundle['questions'],map(int,p)))
    descriptions={k:options[int(v)-1] for k,options,v in zip(bundle['questions'],bundle['options'],p)}
    print(json.dumps({'smiles':smiles,'prediction':codes,'descriptions':descriptions},ensure_ascii=False))
