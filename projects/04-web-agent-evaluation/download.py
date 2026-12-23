from pathlib import Path
import os,shutil,subprocess
root=Path(__file__).resolve().parent
(root/'work/test').mkdir(parents=True,exist_ok=True)
os.chdir(root/'work')
shutil.copy(root/'data/selected.json','selected.json')
url='https://huggingface.co/datasets/McGill-NLP/agent-reward-bench/resolve/b6d17e646009d6cb63d5dd7be78807b680693f61/'
for name in ('annotations.csv','splits.csv'):
 subprocess.run(['curl','-fsSL',url+'data/'+name,'-o',name],check=True)
import csv,subprocess,concurrent.futures,pathlib
d={r[0] for r in csv.reader(open('splits.csv')) if r[1]=='webarena' and r[2]=='test'}
a={(r[2],r[3],r[4]) for r in csv.reader(open('annotations.csv')) if r[2] in d}
import json,time
def get(t):
 i,m,e=t
 p=pathlib.Path('test',i+'_'+m+'.json')
 if p.exists():return
 for _ in range(3):
  try:
   x=json.loads(subprocess.check_output(['curl','-fsSL','--max-time','85',url+'cleaned/webarena/'+m+'/'+e+'/'+i+'.json']))
   assert x['agent']==m and x['steps']
   p.write_text(json.dumps(dict(goal=x['goal'],steps=[{k:s.get(k) for k in ('action','last_action_error','axtree_pruned')} for s in x['steps']])))
   return
  except Exception:time.sleep(2)
 print('failed',i,m)
with concurrent.futures.ThreadPoolExecutor(7) as pool:list(pool.map(get,sorted(a)))
assert len(a)==310 and len(list(pathlib.Path('test').glob('*.json')))==310, 'Incomplete download. Run download.py again.'
