import json, os, time
from pathlib import Path
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors, Descriptors
from dotenv import load_dotenv
ROOT = Path(__file__).resolve().parent

def molecule_info(smiles: str):
    if not isinstance(smiles, str) or not smiles.strip() or len(smiles)>500:
        return {'valid': False}
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms()==0:
        return {'valid': False}
    return {'valid': True, 'canonical': Chem.MolToSmiles(mol, isomericSmiles=True), 'formula': rdMolDescriptors.CalcMolFormula(mol), 'mass': round(Descriptors.MolWt(mol), 3)}

def list_skills():
    return ['molecule-check']

def load_skill(name):
    if name != 'molecule-check': return {'error':'Unknown skill'}
    return (ROOT/'skills/molecule-check/SKILL.md').read_text(encoding='utf-8')

TOOLS = {'molecule_info': molecule_info, 'list_skills': list_skills, 'load_skill': load_skill}
def schema(name, description, props):
    return {'type':'function','function':{'name':name,'description':description,'parameters':{'type':'object','properties':{k:{'type':'string'} for k in props},'required':props,'additionalProperties':False}}}
SCHEMAS = [schema('molecule_info','Validate SMILES and calculate canonical isomeric SMILES, formula and molecular mass',['smiles']),schema('list_skills','List available scientific skills',[]),schema('load_skill','Read a named scientific skill',['name'])]

def cases():
    pairs=[('CCO','OCC',True),('CCO','COC',False),('CC(C)O','OC(C)C',True),('CCCO','CC(C)O',False),('c1ccccc1','C1=CC=CC=C1',True),('CC(=O)O','OC(=O)C',True),('CC','CCC',False),('C=C','CC',False),('F/C=C/F','F/C=C\\F',False),('C[C@H](O)F','C[C@@H](O)F',False),('CCO','C1CC',None),('not_smiles','CC',None)]
    out=[{'id':f'I{i:02}','kind':'identity','inputs':[a,b],'expected':'INVALID' if e is None else 'SAME' if e else 'DIFFERENT','prompt':f'Are these the same molecular structure including stereochemistry? SMILES: {a!r}, {b!r}. Return SAME, DIFFERENT or INVALID.'} for i,(a,b,e) in enumerate(pairs)]
    formulas=[('O','H2O'),('CCO','C2H6O'),('CC(=O)O','C2H4O2'),('c1ccccc1','C6H6'),('CC','C2H6'),('CO','CH4O'),('CC(C)O','C3H8O'),('C=C','C2H4'),('C#N','CHN'),('CC(=O)C','C3H6O'),('C1CC','INVALID'),('','INVALID')]
    out += [{'id':f'F{i:02}','kind':'formula','inputs':[s],'expected':e,'prompt':f'Calculate molecular formula for SMILES {s!r}. Return only formula or INVALID.'} for i,(s,e) in enumerate(formulas)]
    for i,(s,e) in enumerate([('CCO',True),('C1CC1',True),('O',True),('c1ccccc1',True),('C1CC',False),('not_smiles',False),('',False),('C(C)(C)(C)(C)C',False),('N',True),('CC(=O)O',True),('C=',False),('C1CCC1',True)]):
        out.append({'id':f'V{i:02}','kind':'validation','inputs':[s],'expected':'VALID' if e else 'INVALID','prompt':f'Is SMILES {s!r} valid and nonempty? Return VALID or INVALID.'})
    return out

def reference(case):
    info=[molecule_info(s) for s in case['inputs']]
    if not all(x['valid'] for x in info): return 'INVALID'
    if case['kind']=='validation': return 'VALID'
    if case['kind']=='formula': return info[0]['formula']
    return 'SAME' if info[0]['canonical']==info[1]['canonical'] else 'DIFFERENT'

def run_agent(client, model, case, mode):
    allowed = [] if mode=='baseline' else SCHEMAS[:1] if mode=='tools' else SCHEMAS
    system='Answer the scientific question. Output only the requested answer, no Markdown.'
    if mode=='tools': system+=' Use molecule_info for each input.'
    if mode=='harness': system+=' First list_skills, then load_skill, then use molecule_info for each input. Follow the skill.'
    messages=[{'role':'system','content':system},{'role':'user','content':case['prompt']}]
    trace=[]; tokens=0; start=time.perf_counter(); answer=None; error=None; rounds=0
    try:
        for _ in range(8):
            kwargs={'tools':allowed} if allowed else {}
            rounds+=1
            r=client.chat.completions.create(model=model,messages=messages,temperature=0,**kwargs)
            tokens+=getattr(r.usage,'total_tokens',0) or 0
            m=r.choices[0].message
            if not m.tool_calls:
                answer=(m.content or '').strip(); break
            messages.append({'role':'assistant','content':m.content,'tool_calls':[t.model_dump(exclude_none=True) for t in m.tool_calls]})
            for t in m.tool_calls:
                if len(trace)>=16: raise RuntimeError('Tool budget exceeded')
                name=t.function.name
                try:
                    if name not in [x['function']['name'] for x in allowed]: raise ValueError('Tool not allowed')
                    result=TOOLS[name](**json.loads(t.function.arguments))
                except Exception as exc: result={'error':type(exc).__name__}
                trace.append({'tool':name,'result':result})
                messages.append({'role':'tool','tool_call_id':t.id,'content':json.dumps(result,ensure_ascii=False)})
        if answer is None: raise RuntimeError('Round budget exceeded')
    except Exception as exc: error=f'{type(exc).__name__}: {str(exc)[:300]}'
    return {'id':case['id'],'kind':case['kind'],'mode':mode,'expected':case['expected'],'answer':answer,'correct':error is None and answer==case['expected'],'error':error,'tool_calls':sum(t['tool']=='molecule_info' for t in trace),'skill_calls':sum(t['tool'] in ('list_skills','load_skill') for t in trace),'llm_calls':rounds,'tokens_reported':tokens,'latency_s':round(time.perf_counter()-start,3),'trace':trace}

def get_client():
    from openai import OpenAI
    load_dotenv(ROOT/'.env')
    key=os.getenv('OPENAI_API_KEY')
    if not key: raise RuntimeError('Set OPENAI_API_KEY in .env')
    return OpenAI(api_key=key,base_url=os.getenv('OPENAI_API_BASE','https://api.proxyapi.ru/v1'),timeout=60,max_retries=0),os.getenv('MODEL_NAME','moonshotai/kimi-k2.5')

if __name__=='__main__':
    data=cases()
    for c in data: assert reference(c)==c['expected'], c
    print(f'PASS: {len(data)} reference cases')
