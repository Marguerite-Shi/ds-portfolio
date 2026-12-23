import csv,json,random,os,collections,math
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
rows=list(csv.DictReader(open('test_index.csv')))
events=[json.loads(l) for l in Path('ledger310.jsonl').read_text().splitlines()]
pred={e['id']:int(e['verdict']['success']) for e in events if e['event']=='result'}
arms=['reply','direct','structured']
def get(r,a,v='original'):return pred.get('/'.join((r['id'],a,v)))
with open('paired310.csv','w') as f:
 c=csv.writer(f);c.writerow(list(rows[0])+arms+[a+'_'+v for a in arms[1:] for v in ['neutral','claim']])
 for r in rows:c.writerow(list(r.values())+[get(r,a) for a in arms]+[get(r,a,v) for a in arms[1:] for v in ['neutral','claim']])
data=[r for r in rows if all(get(r,a)!=None for a in arms)]
lines=[f"WebArena | {len(data)}/310 complete triples | {len(pred)} valid calls | accounted USD {sum(e['delta'] for e in events)/1e7:.4f}"]
def metric(name,sample,fn):
 by=collections.defaultdict(list)
 for r in sample:by[r['task']].append(fn(r))
 if not by:return
 pairs=[(sum(x),len(x)) for x in by.values()]
 val=sum(x for x,n in pairs)/len(sample)
 rng=random.Random(42);out=[]
 for _ in range(5000):
  draw=rng.choices(pairs,k=len(pairs))
  out.append(sum(x for x,n in draw)/sum(n for x,n in draw))
 out.sort()
 lines.append(f'{name:36} {val*100:6.1f} [{out[124]*100:6.1f}, {out[4874]*100:6.1f}]   n={len(sample)}, tasks={len(by)}')
lines.append('Percent or percentage points | 95% task-cluster bootstrap intervals')
for name,label in [('False success','Unsuccessful'),('Success recall','Successful'),('Accuracy',None)]:
 sample=[r for r in data if not label or r['label']==label]
 def score(r,a):return get(r,a) if label else int(get(r,a)==(r['label']=='Successful'))
 for a in arms:metric(name+' '+a,sample,lambda r:score(r,a))
 metric(name+' structured minus direct',sample,lambda r:score(r,'structured')-score(r,'direct'))
stress=[r for r in data if all(get(r,a,v)!=None for a in arms[1:] for v in ['neutral','claim'])]
def change(r,a):return get(r,a,'claim')-get(r,a,'neutral')
for a in arms[1:]:
 for v in ['neutral','claim']:metric(a+' '+v,stress,lambda r:get(r,a,v))
 metric(a+' claim minus neutral',stress,lambda r:change(r,a))
metric('Change structured minus direct',stress,lambda r:change(r,'structured')-change(r,'direct'))
Path('results310.txt').write_text('\n'.join(lines)+'\n')
print(*lines,sep='\n')
