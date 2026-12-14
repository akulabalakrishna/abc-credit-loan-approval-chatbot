"""Assignment records reconstructed without invented applicant values."""
from pathlib import Path
import pandas as pd
import hashlib, json
ROOT=Path(__file__).resolve().parents[1]
def cases():
    source=ROOT/'data/training_data.csv'
    expected=json.loads((ROOT/'models/metadata.json').read_text(encoding='utf-8'))['training_data']['sha256']
    if hashlib.sha256(source.read_bytes()).hexdigest()!=expected:
        raise ValueError('Supplied dataset hash changed; revalidate case selection')
    raw=pd.read_csv(source,dtype=str)
    out={}
    for name,index in [('approve',0),('decline',1),('approve_with_verification',8)]:
        r=raw.iloc[index]; price=float(r.Loan_Amount)*100/float(r.LTV)
        answers=[str(int(float(r.Age))),r.Model_Description,str(price),str(price-float(r.Loan_Amount)),r.Pincode,'yes' if r.PAST_LOANS_ACTIVE=='PAST_LOANS_ACTIVE' else 'no',r.Employment_Type]
        if r.Employment_Type not in {'STU','NONEARNMEM'}: answers.append(r.Net_salary)
        out[name]=answers
    return out
