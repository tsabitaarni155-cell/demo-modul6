from pathlib import Path
import json
import joblib
import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,f1_score,classification_report,ConfusionMatrixDisplay
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent

def train():
    X,y=load_digits(return_X_y=True)
    a,b,c,d=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,random_state=42))
    model.fit(a,c); pred=model.predict(b)
    joblib.dump(model,ROOT/'digits_model.joblib')
    metrics={'dataset':'sklearn Digits','model':'StandardScaler + LogisticRegression','train_size':len(a),'test_size':len(b),'accuracy':float(accuracy_score(d,pred)),'macro_f1':float(f1_score(d,pred,average='macro')),'sklearn':sklearn.__version__,'seed':42,'report':classification_report(d,pred,output_dict=True,zero_division=0)}
    (ROOT/'metrics.json').write_text(json.dumps(metrics,indent=2))
    samples=[]
    for label in range(10):
        i=int(np.flatnonzero(d==label)[0]); samples.append({'label':label,'pixels':b[i].astype(int).tolist()})
    (ROOT/'samples.json').write_text(json.dumps(samples))
    ConfusionMatrixDisplay.from_predictions(d,pred,cmap='Blues',colorbar=False);plt.title('Digits / held-out test');plt.tight_layout();plt.savefig(ROOT/'confusion.png',dpi=150);plt.close()
    print(json.dumps({k:v for k,v in metrics.items() if k!='report'},indent=2))
if __name__=='__main__':train()
