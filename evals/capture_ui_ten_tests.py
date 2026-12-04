import json,re
from pathlib import Path
from datetime import datetime,timezone
root=Path('evals/results');root.mkdir(exist_ok=True)
files=[Path.home()/'.lmstudio/conversations'/x for x in ['1796351785130.conversation.json','1796352483464.conversation.json']]
expected=['94','94','94','ind','14','UNKNOWN','[1,4,9,12]','KHÔNG','return sum(range(1, n + 1))','DONE']
rows=[]
for chat_no,p in enumerate(files,1):
 d=json.loads(p.read_text(encoding='utf-8'));prompt=None
 for m in d['messages']:
  v=m['versions'][m.get('currentlySelected',0)]
  if v['role']=='user':prompt=''.join(b.get('text','') for b in v.get('content',[]))
  elif v['role']=='assistant' and prompt is not None:
   steps=v.get('steps',[]);text=''.join(b.get('text','') for s in steps for b in s.get('content',[]));info=next((s['genInfo'] for s in steps if s.get('genInfo')), {})
   i=len(rows);clean=re.sub(r'^\s*<think>\s*</think>\s*','',text)
   rows.append({'id':f'T{i+1:02}','chat':chat_no,'prompt':prompt,'expected':expected[i], 'response':text,'strict_pass':text.strip()==expected[i], 'pass_after_empty_think_removed':clean.strip()==expected[i], 'human_labels':text.count('Human:'),'ai_labels':text.count('AI:'),'generation_info':info})
   prompt=None
summary={'tests':len(rows),'strict_passes':sum(r['strict_pass'] for r in rows),'passes_after_removing_empty_think':sum(r['pass_after_empty_think_removed'] for r in rows),'max_token_stops':sum(r['generation_info'].get('stats',{}).get('stopReason')=='maxPredictedTokensReached' for r in rows),'user_stops':sum(r['generation_info'].get('stats',{}).get('stopReason')=='userStopped' for r in rows),'eos_stops':sum(r['generation_info'].get('stats',{}).get('stopReason')=='eosFound' for r in rows)}
report={'summary':summary,'source_conversations':[str(p) for p in files],'context_switch':{'after':'T08','used_tokens':3892,'capacity':4096,'reason':'Reserve room for next prompt and 256 generated tokens before overflow.'},'limitations':['Sequential chat test; later answers are influenced by earlier generated history. Not 10 independent trials.','T01 was manually stopped without the 256-token cap; T02-T10 used 256 tokens.','Temperature observed 0.8; template/config unchanged except enabling output cap.','Strict score includes raw think markup; normalized score removes only leading empty think block.','No train/validation loss or matched base run: no overfit percentage can be estimated.'],'results':rows}
out=root/('ui_ten_tests_'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')+'.json');out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(out.resolve());print(json.dumps(summary))
