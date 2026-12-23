import json,hashlib
from pathlib import Path
from datetime import datetime,timezone
root=Path('evals/results');base=json.loads((root/'ui_ten_tests_20261204-024946.json').read_text(encoding='utf-8'));template=Path('templates/qwen35_v4_from_gguf.jinja').read_text(encoding='utf-8');rows=[]
paths=[Path.home()/'.lmstudio/conversations'/n for n in ['1796352782851.conversation.json','1796353092973.conversation.json']]
for chat,p in enumerate(paths,1):
 d=json.loads(p.read_text(encoding='utf-8'));prompt=None
 for m in d['messages']:
  v=m['versions'][m.get('currentlySelected',0)]
  if v['role']=='user':prompt=''.join(b.get('text','') for b in v.get('content',[]))
  elif v['role']=='assistant' and prompt:
   steps=v.get('steps',[]);reasoning='';visible='';infos=[]
   for s in steps:
    text=''.join(b.get('text','') for b in s.get('content',[]))
    if s.get('style',{}).get('type')=='thinking':reasoning+=text
    else:visible+=text
    if s.get('genInfo'):infos.append(s['genInfo'])
   i=len(rows);assert prompt==base['results'][i]['prompt']
   g=infos[0];actual=next(f['value']['jinjaPromptTemplate']['template'] for f in g['loadModelConfig']['fields'] if f['key']=='llm.load.promptTemplate')
   rows.append({'id':base['results'][i]['id'],'chat':chat,'prompt':prompt,'expected':base['results'][i]['expected'],'reasoning':reasoning,'visible':visible,'strict_pass':visible.strip()==base['results'][i]['expected'],'template_matches_gguf':actual==template,'generation_info':g,'steps':steps})
   prompt=None
summary={'tests':len(rows),'visible_passes':sum(r['strict_pass'] for r in rows),'empty_visible':sum(not r['visible'].strip() for r in rows),'max_token_stops':sum(r['generation_info']['stats']['stopReason']=='maxPredictedTokensReached' for r in rows),'literal_Human_or_AI_labels':sum('Human:' in (r['reasoning']+r['visible']) or 'AI:' in (r['reasoning']+r['visible']) for r in rows),'all_templates_match_gguf':all(r['template_matches_gguf'] for r in rows)}
report={'summary':summary,'template_sha256':hashlib.sha256(template.encode()).hexdigest(),'sources':[str(p) for p in paths],'baseline_file':'ui_ten_tests_20261204-024946.json','limitations':['T01 baseline was manually stopped, not capped; remaining baseline and all corrected runs capped at 256.','Same prompts and 8+2 chat split, stochastic sampling without a fixed matched seed; one run each.','Corrected native template enables proper thinking parsing; 256-token caps measure short-budget completion, not unlimited reasoning accuracy.','Legacy prediction template remains stored but LM Studio UI states load template controls rendering with Engine Protocol.','No loss logs: cannot quantify overfit.'],'results':rows}
p=root/('ui_template_corrected_'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')+'.json');p.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(p.resolve());print(json.dumps(summary))
