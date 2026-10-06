"""CPU-only structural features shared by training and inference."""
import sys
import warnings
from pathlib import Path
import numpy as np
from rdkit import Chem,DataStructs,RDLogger
from rdkit.Chem import Descriptors,MACCSkeys,rdFingerprintGenerator

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.polymer_features import compute_polymer_features

DESCRIPTORS=tuple(Descriptors._descList)
MORGAN=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)


def featurize(smiles_list):
    RDLogger.DisableLog('rdApp.*')
    output=[];names=None
    for smiles in smiles_list:
        mol=Chem.MolFromSmiles(smiles)
        if mol is None:raise ValueError('Invalid SMILES')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            polymer=compute_polymer_features(mol)
            values=[]
            for name,fn in DESCRIPTORS:
                try:values.append(float(fn(mol)))
                except Exception:values.append(0.)
        morgan=np.zeros(2048,dtype=np.float32)
        DataStructs.ConvertToNumpyArray(MORGAN.GetFingerprint(mol),morgan)
        maccs=np.zeros(167,dtype=np.float32)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol),maccs)
        descriptor_names=[n for n,_ in DESCRIPTORS]
        if names is None:
            names=['poly_'+k for k in polymer]+['rdkit_'+k for k in descriptor_names]+[f'morgan_{i}' for i in range(2048)]+[f'maccs_{i}' for i in range(167)]
        output.append(list(polymer.values())+values+list(morgan)+list(maccs))
    matrix=np.asarray(output,dtype=np.float32)
    matrix=np.nan_to_num(matrix,nan=0.,posinf=1e6,neginf=-1e6)
    return np.clip(matrix,-1e6,1e6),names


def predict(bundle,X):
    return np.column_stack([encoder.inverse_transform(np.asarray(model.predict(X)).reshape(-1).astype(int))
                            for model,encoder in zip(bundle['heads'],bundle['encoders'])])
