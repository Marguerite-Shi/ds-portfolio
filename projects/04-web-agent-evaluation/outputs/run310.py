from pathlib import Path
import fcntl,getpass,hashlib,json,os,sys,time,urllib.request,urllib.error,subprocess
root=Path(__file__).resolve().parent
os.chdir(root)
lock=open('../work/run.lock','a')
try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:sys.exit('已有实验运行中')
raw=Path('../work/requests.jsonl').read_bytes()
digest=hashlib.sha256(raw).hexdigest()
if digest!=Path('protocol.sha256').read_text():sys.exit('Protocol mismatch')
jobs=[json.loads(l) for l in raw.splitlines()]
assert len(jobs)>=930 and len(set(j['id'] for j in jobs))==len(jobs)
log=Path('ledger310.jsonl')
spent=0;done={};pending={}
def record(r):
 global spent
 assert r['protocol']==digest
 spent+=r['delta']
 if r['event']=='reserve':pending[r['id']]=r['delta']
 else:
  pending.pop(r['id'],None)
  if r['event']=='result':done[r['id']]=r
if log.exists():
 for l in log.read_text().splitlines():record(json.loads(l))
def save(**r):
 r['protocol']=digest
 with log.open('a') as f:
  print(json.dumps(r),file=f);f.flush();os.fsync(f.fileno())
 record(r)
print('Completed',len(done),'/',len(jobs),'accounted USD',spent/1e7,'limit $4')
if '--run' not in sys.argv:sys.exit()
key=None
for j in jobs:
 k=j['id']
 if k in done:continue
 cost=j['reserve']
 for tries in range(5):
  if spent+cost>40000000:sys.exit('Stopped before $4 budget. Run summary310.py for partial results.')
  if not key:
   key=getpass.getpass('OpenAI API key (hidden): ').strip()
   if not key.startswith('sk-') or not key.isascii() or not key.isprintable():sys.exit('Check key')
  req=urllib.request.Request('https://api.openai.com/v1/chat/completions',data=json.dumps(j['body']).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
  save(event='reserve',id=k,delta=cost)
  try:
   with urllib.request.urlopen(req,timeout=100) as resp:x=json.load(resp)
  except urllib.error.HTTPError as e:
   if e.code in (400,401,403,404,429):save(event='reject',id=k,delta=-cost)
   if e.code!=429 and e.code<500:sys.exit('HTTP '+str(e.code))
   print('HTTP',e.code,'backoff');time.sleep(10*(tries+1));continue
  except (OSError,ValueError):
   print('Network error, reservation retained');time.sleep(10);continue
  u=x['usage'];actual=u['prompt_tokens']*4+u['completion_tokens']*16
  try:
   v=json.loads(x['choices'][0]['message']['content'])
   assert isinstance(v,dict) and type(v.get('success')) is bool
  except (KeyError,ValueError,TypeError,IndexError,AssertionError):
   save(event='invalid',id=k,delta=actual-cost,usage=u);continue
  save(event='result',id=k,delta=actual-cost,usage=u,model=x['model'],request=x['id'],verdict=v)
  print(len(done),'/',len(jobs),'USD %.4f'%(spent/1e7),flush=True)
  if len(done)==930:subprocess.run([sys.executable,'summary310.py'])
  break
 else:sys.exit('Paused after five attempts. Reopen to resume.')
subprocess.run([sys.executable,'summary310.py'],check=True)
