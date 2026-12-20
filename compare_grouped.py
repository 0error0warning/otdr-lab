#!/usr/bin/env python3
"""Paired validation comparison with prefix-cluster bootstrap.

Input CSVs must have columns id,true,pred. IDs are matched exactly. The cluster
is the filename stem before `_single_data_`; rows lacking that marker form their
own filename-stem cluster. This is a validation-analysis tool, not proof that the
prefix is the true physical acquisition session.
"""
import argparse,csv,json,re
from collections import defaultdict
from pathlib import Path
import numpy as np

LABELS=['background','digging','knocking','watering','shaking','walking']
K=6

def read(path):
 out={}
 with Path(path).open(encoding='utf-8-sig',newline='')as f:
  r=csv.DictReader(f)
  if r.fieldnames!=['id','true','pred']:raise ValueError('expected id,true,pred header')
  for row in r:
   q=row['id']
   if not q or q in out:raise ValueError('missing or duplicate id')
   out[q]=(int(row['true']),int(row['pred']))
 if not out:raise ValueError('empty file')
 return out

def cluster(q):
 return q.rsplit('_single_data_',1)[0] if '_single_data_' in q else q.rsplit('.',1)[0]

def cm_of(pairs):
 cm=np.zeros((K,K),dtype=np.int64)
 for t,p in pairs:cm[t,p]+=1
 return cm

def div(num,den):return float(num/den)if den else None

def metrics(cm):
 cm=np.asarray(cm);n=int(cm.sum());support=cm.sum(1);pred=cm.sum(0);hit=np.diag(cm)
 f1=np.zeros(K,dtype=float)
 valid=(support+pred)>0
 f1[valid]=2*hit[valid]/(support[valid]+pred[valid])
 missed=int(cm[1:,0].sum());false=int(support[0]-cm[0,0])
 return {'n':n,'accuracy':float(hit.sum()/n),'macro_f1':float(f1.mean())if bool((support>0).all())else None,'fnr':div(missed,int(support[1:].sum())),'nar':div(false,int(pred[1:].sum())),'confusion':cm.astype(int).tolist(),'support':support.astype(int).tolist(),'class_f1':dict(zip(LABELS,map(float,f1)))}

def arrange(a,b):
 if set(a)!=set(b):raise ValueError('sample IDs differ')
 groups=defaultdict(list)
 for q in a:
  if a[q][0]!=b[q][0]:raise ValueError('ground truth conflict for '+q)
  groups[cluster(q)].append(q)
 keys=sorted(groups)
 ca=[];cb=[];sizes=[]
 for g in keys:
  ca.append(cm_of(a[q]for q in groups[g]));cb.append(cm_of(b[q]for q in groups[g]));sizes.append(len(groups[g]))
 return keys,np.array(ca),np.array(cb),np.array(sizes)

def bootstrap(ca,cb,boots,seed):
 rng=np.random.default_rng(seed);C=len(ca);idx=np.arange(C)
 keys=('accuracy','macro_f1','fnr','nar');ds={k:[]for k in keys}
 ma0=metrics(ca.sum(0));mb0=metrics(cb.sum(0))
 for _ in range(boots):
  mult=np.bincount(rng.integers(0,C,C),minlength=C).astype(np.int64)
  xa=np.tensordot(mult,ca,axes=1);xb=np.tensordot(mult,cb,axes=1)
  ma=metrics(xa);mb=metrics(xb)
  for k in keys:
   if ma[k] is not None and mb[k] is not None:ds[k].append(mb[k]-ma[k])
 out={}
 for k,v in ds.items():
  z=np.array(v)
  point=mb0[k]-ma0[k]if ma0[k] is not None and mb0[k] is not None else None
  if len(z):
   out[k]={'delta':point,'boot_mean':float(z.mean()),'p2_5':float(np.percentile(z,2.5)),'median':float(np.percentile(z,50)),'p97_5':float(np.percentile(z,97.5)),'boots':len(z)}
  else:out[k]={'delta':point,'boot_mean':None,'p2_5':None,'median':None,'p97_5':None,'boots':0}
 return out

def transitions(a,b):
 fixed=[];broken=[];other=0
 for q,(t,old)in a.items():
  new=b[q][1]
  if old!=t and new==t:fixed.append((q,t,old,new))
  elif old==t and new!=t:broken.append((q,t,old,new))
  elif old!=new:other+=1
 return fixed,broken,other

def main():
 ap=argparse.ArgumentParser();ap.add_argument('baseline');ap.add_argument('candidate');ap.add_argument('--boots',type=int,default=10000);ap.add_argument('--seed',type=int,default=7);args=ap.parse_args()
 a=read(args.baseline);b=read(args.candidate);keys,ca,cb,sizes=arrange(a,b);ma=metrics(ca.sum(0));mb=metrics(cb.sum(0));fixed,broken,other=transitions(a,b)
 per_cluster=[]
 for i,g in enumerate(keys):
  xa=metrics(ca[i]);xb=metrics(cb[i]);per_cluster.append({'cluster':g,'n':int(sizes[i]),'baseline_accuracy':xa['accuracy'],'candidate_accuracy':xb['accuracy'],'delta_accuracy':xb['accuracy']-xa['accuracy'],'baseline_errors':int(sizes[i]-ca[i].trace()),'candidate_errors':int(sizes[i]-cb[i].trace())})
 out={'assumption':'filename prefix before _single_data_ is treated as a dependent cluster; this is an audit assumption, not proven acquisition metadata','clusters':len(keys),'rows':ma['n'],'cluster_size':{'min':int(sizes.min()),'median':float(np.median(sizes)),'max':int(sizes.max()),'mean':float(sizes.mean())},'baseline':ma,'candidate':mb,'paired':{'fixed':len(fixed),'broken':len(broken),'net_correct':len(fixed)-len(broken),'other_changed_wrong_to_wrong':other},'cluster_bootstrap_delta_candidate_minus_baseline':bootstrap(ca,cb,args.boots,args.seed),'worst_regressions':sorted(per_cluster,key=lambda x:x['delta_accuracy'])[:10],'largest_gains':sorted(per_cluster,key=lambda x:-x['delta_accuracy'])[:10],'fixed_examples':fixed[:20],'broken_examples':broken[:20]}
 print(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
