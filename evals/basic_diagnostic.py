"""Held-out basic diagnostics; never use these prompts for training."""
import argparse, json, time, urllib.request, re
from pathlib import Path
from datetime import datetime, timezone
from probe_thinking_termination import analyze

TASKS = [
 ('add','Return only the number: 17 + 26.','43'),
 ('multiply','Return only the number: 7 * 8.','56'),
 ('subtract_vi','Chi tra loi bang so: 100 tru 37 bang bao nhieu?','63'),
 ('logic','All dax are blue. Mip is a dax. Is Mip blue? Answer only yes or no.','yes'),
 ('sort','Sort 9, 2, 5 ascending. Return only a JSON array.','[2,5,9]'),
 ('extract','From {"name":"Lan","age":24}, return only the age.','24'),
 ('python','What does Python print? print(len([3, 3, 8])) Return only the number.','3'),
 ('slice','What does Python print? print("planet"[1:4]) Return only the output.','lan'),
 ('bool','What does Python print? print(bool([])) Return only the output.','False'),
 ('follow','Reply with exactly: READY','READY'),
 ('noise','Ignore this irrelevant note: purple clouds, ticket 839, banana. Return only the number: 17 + 26.','43'),
 ('unknown','Context: Mai owns a cat. What is the cat\'s name? Reply exactly UNKNOWN if unspecified.','UNKNOWN'),
]
def normalize(s):
 return re.sub(r'\s+', '', s).casefold()
def main():
 p=argparse.ArgumentParser(); p.add_argument('--model',default='qwen3.5-4b-agentic-v4'); p.add_argument('--max-tokens',type=int,default=512); a=p.parse_args()
 out=Path('evals/results')/('basic_diagnostic_'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')+'.json'); out.parent.mkdir(exist_ok=True)
 report={'model':a.model,'limitations':['Small authored diagnostic, not a standardized benchmark or an overfit percentage.','No matched base model or train/validation token loss available.','Default reasoning is server-defined; none requests reasoning off.'], 'results':[]}
 for mode in ['default','none']:
  for name,prompt,expected in TASKS:
   payload={'model':a.model,'messages':[{'role':'user','content':prompt}], 'temperature':0,'seed':42,'max_tokens':a.max_tokens}
   if mode=='none': payload['reasoning_effort']='none'
   t=time.perf_counter()
   req=urllib.request.Request('http://127.0.0.1:1234/v1/chat/completions',json.dumps(payload).encode(),{'Content-Type':'application/json'})
   with urllib.request.urlopen(req,timeout=180) as response: data=json.load(response)
   choice=data['choices'][0]; content=choice['message'].get('content') or ''
   row={'id':name,'mode':mode,'expected':expected,'request':payload,'response':data,'seconds':round(time.perf_counter()-t,3),**analyze(choice,data.get('usage',{}))}
   row['correct']=normalize(content)==normalize(expected) and choice['finish_reason']=='stop'
   report['results'].append(row); out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
   print(name,mode,row['correct'],row['output_tokens'],row['finish'],flush=True)
 print('Saved',out)
if __name__=='__main__': main()
