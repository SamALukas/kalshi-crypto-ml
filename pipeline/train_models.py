import argparse, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from modeling import load_data, load_metadata, build_samples, split_markets, LEVELS, PAIRS

def score(y, p):
    pred = (p >= .5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return {"n":len(y), "accuracy":accuracy_score(y,pred),
            "precision":precision_score(y,pred,zero_division=0),
            "recall":recall_score(y,pred,zero_division=0),
            "f1":f1_score(y,pred,zero_division=0),
            "coverage":float(pred.mean()), "baseline_yes_rate":float(np.mean(y)),
            "roc_auc":roc_auc_score(y,p) if len(np.unique(y))==2 else None,
            "tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}

def run_svm(frame, splits, out):
    train_idx, val_idx, test_idx = splits
    rows=[]
    for level in LEVELS:
        for pair in PAIRS:
            sub=frame.index[frame.entry_level.eq(level)].to_numpy()
            tr=np.intersect1d(sub,train_idx); va=np.intersect1d(sub,val_idx); te=np.intersect1d(sub,test_idx)
            if min(len(tr),len(va),len(te)) < 5 or frame.loc[tr,"outcome_yes"].nunique() < 2: continue
            model=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),
                SVC(kernel="rbf",C=1,gamma="scale",probability=True,class_weight="balanced",random_state=42))
            model.fit(frame.loc[tr,list(pair)],frame.loc[tr,"outcome_yes"])
            for part,idx in [("validation",va),("test",te)]:
                p=model.predict_proba(frame.loc[idx,list(pair)])[:,1]
                row={"model":"RBF_SVM","entry_level":level,"features":" + ".join(pair),"split":part}
                row.update(score(frame.loc[idx,"outcome_yes"].to_numpy(),p)); rows.append(row)
    result=pd.DataFrame(rows); result.to_csv(out/"svm_feature_pair_results.csv",index=False)
    return result

def run_torch(frame, seqs, splits, out, epochs):
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader,TensorDataset
    except Exception as e:
        warnings.warn(f"PyTorch unavailable; skipping CNN/LSTM: {e}"); return pd.DataFrame()
    torch.manual_seed(42); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class C1(nn.Module):
        def __init__(self):
            super().__init__(); self.net=nn.Sequential(nn.Conv1d(5,32,5,padding=2),nn.ReLU(),nn.MaxPool1d(2),
                nn.Conv1d(32,64,5,padding=2),nn.ReLU(),nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Linear(64,1))
        def forward(self,x): return self.net(x)
    class C2(nn.Module):
        def __init__(self):
            super().__init__(); self.net=nn.Sequential(nn.Conv2d(1,16,(5,3),padding=(2,1)),nn.ReLU(),
                nn.MaxPool2d((2,1)),nn.Conv2d(16,32,(5,3),padding=(2,1)),nn.ReLU(),
                nn.AdaptiveAvgPool2d((1,1)),nn.Flatten(),nn.Linear(32,1))
        def forward(self,x): return self.net(x)
    class LSTM(nn.Module):
        def __init__(self):
            super().__init__(); self.rnn=nn.LSTM(5,64,batch_first=True); self.fc=nn.Linear(64,1)
        def forward(self,x):
            z,_=self.rnn(x); return self.fc(z[:,-1])
    rows=[]; train_idx,val_idx,test_idx=splits
    specs=[("1D_CNN_300s","cnn",C1,"conv1"),("2D_CNN_300s","cnn",C2,"conv2"),("LSTM_60s","lstm",LSTM,"lstm")]
    y=frame.outcome_yes.to_numpy(np.float32)
    for level in LEVELS:
        ids=frame.index[frame.entry_level.eq(level)].to_numpy()
        tr=np.intersect1d(ids,train_idx); va=np.intersect1d(ids,val_idx); te=np.intersect1d(ids,test_idx)
        if min(len(tr),len(va),len(te))<10: continue
        for name,key,model_class,layout in specs:
            x=seqs[key]; mean=x[tr].mean((0,1),keepdims=True); std=x[tr].std((0,1),keepdims=True)+1e-6
            xn=(x-mean)/std
            def tx(idx):
                a=xn[idx]
                if layout=="conv1": a=a.transpose(0,2,1)
                if layout=="conv2": a=a[:,None,:,:]
                return torch.tensor(a,dtype=torch.float32)
            def loader(idx,shuffle):
                return DataLoader(TensorDataset(tx(idx),torch.tensor(y[idx,None])),batch_size=128,shuffle=shuffle)
            torch.manual_seed(42)
            model=model_class().to(device)  # fresh weights for every entry level
            opt=torch.optim.Adam(model.parameters(),lr=.001); lossfn=nn.BCEWithLogitsLoss()
            best=float("inf"); state=None; stale=0
            for ep in range(epochs):
                model.train()
                for xb,yb in loader(tr,True):
                    opt.zero_grad(); loss=lossfn(model(xb.to(device)),yb.to(device)); loss.backward(); opt.step()
                model.eval(); losses=[]
                with torch.no_grad():
                    for xb,yb in loader(va,False): losses.append(lossfn(model(xb.to(device)),yb.to(device)).item())
                vl=float(np.mean(losses))
                if vl<best: best=vl; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; stale=0
                else:
                    stale+=1
                    if stale>=5: break
            if state: model.load_state_dict(state)
            def predict(idx):
                model.eval(); p=[]
                with torch.no_grad():
                    for xb,_ in loader(idx,False): p.extend(torch.sigmoid(model(xb.to(device))).cpu().numpy().ravel())
                return np.array(p)
            torch.save({"state_dict":model.state_dict(),"mean":mean,"std":std,"name":name,"entry_level":level},
                       out/f"{name}_{level:.2f}.pt")
            for part,idx in [("validation",va),("test",te)]:
                row={"model":name,"entry_level":level,"features":"5-channel sequence","split":part,
                     "best_validation_loss":best,"epochs_run":ep+1}
                row.update(score(y[idx],predict(idx))); rows.append(row)
    res=pd.DataFrame(rows); res.to_csv(out/"neural_model_results.csv",index=False); return res

def main():
    p=argparse.ArgumentParser(description="Offline historical ML evaluation")
    p.add_argument("--db",required=True); p.add_argument("--metadata",default="market_metadata.csv")
    p.add_argument("--output",default="model_results"); p.add_argument("--epochs",type=int,default=30)
    a=p.parse_args(); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    data=load_data(a.db); meta=load_metadata(a.metadata)
    frame,seqs=build_samples(data,meta); splits=split_markets(frame)
    frame.to_csv(out/"model_samples.csv",index=False)
    summary={"samples":len(frame),"markets":int(frame.ticker.nunique()),
             "train_samples":len(splits[0]),"validation_samples":len(splits[1]),"test_samples":len(splits[2]),
             "train_markets":int(frame.loc[splits[0],"ticker"].nunique()),
             "validation_markets":int(frame.loc[splits[1],"ticker"].nunique()),
             "test_markets":int(frame.loc[splits[2],"ticker"].nunique()),
             "split":"chronological by ticker; no ticker crosses partitions"}
    (out/"split_summary.json").write_text(json.dumps(summary,indent=2))
    svm=run_svm(frame,splits,out); neural=run_torch(frame,seqs,splits,out,a.epochs)
    pd.concat([svm,neural],ignore_index=True,sort=False).to_csv(out/"all_model_results.csv",index=False)
    print(json.dumps(summary,indent=2)); print("Saved results to",out.resolve())

if __name__=="__main__": main()
