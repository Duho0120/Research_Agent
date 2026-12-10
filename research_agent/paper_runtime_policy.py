"""One app policy adapter; the Knowledge service remains the budget authority."""
import ast
import json
import os
import sqlite3
from pathlib import Path
from .paths import project_root

MAX_INPUT_BYTES=250000
# 4000 truncated research_candidate_screening's structured output mid-JSON for any
# nonTrivial candidate set, surfacing as a generic "StreamInterruptedError" because the
# Responses API's own 'response.incomplete' terminal event isn't distinguished from an
# actual dropped connection. 12000 is research_knowledge.analysis.OpenAIProvider's own
# hard ceiling (it raises if asked to go higher), so this is the most headroom available
# without changing the Knowledge service itself.
MAX_OUTPUT_TOKENS=12000


def snapshot():
    source=Path(os.environ.get('RESEARCH_AGENT_KNOWLEDGE_ROOT',str(Path(os.environ.get('RESEARCH_AGENT_PAPER_APP_SOURCE',str(project_root()))).parent/'Research_Agent-Knowledge')))
    model=None
    try:
        module=source/'src/research_knowledge/search_workflow.py'
        if not module.is_file() and not os.environ.get('RESEARCH_AGENT_KNOWLEDGE_ROOT'):
            import importlib.util
            spec=importlib.util.find_spec('research_knowledge.search_workflow')
            if spec and spec.origin:module=Path(spec.origin);source=module.parents[2]
        tree=ast.parse(module.read_text(encoding='utf-8'))
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='prepare')
        default=next(v for k,v in zip(fn.args.kwonlyargs,fn.args.kw_defaults) if k.arg=='model')
        model=ast.literal_eval(default)
    except (OSError,ValueError,StopIteration,SyntaxError,ModuleNotFoundError):pass
    policy={'model':model,'reasoning_effort':'medium','input_limit':MAX_INPUT_BYTES,'output_limit':MAX_OUTPUT_TOKENS,
            'per_request_krw':700,'daily_krw':5000,'source':'service_defaults'}
    db=source/'data/policy-ledger/knowledge.sqlite3'
    if db.is_file():
        try:
            with sqlite3.connect(db.as_uri()+'?mode=ro',uri=True,timeout=1) as con:
                row=con.execute("SELECT payload FROM records WHERE kind='paper_policy' AND id='current'").fetchone()
            if row:
                values=json.loads(row[0]);policy.update({k:values[k] for k in ('per_request_krw','daily_krw')});policy['source']='service_ledger'
        except (OSError,ValueError,sqlite3.Error):pass
    return policy


def remaining(operation_id):
    from datetime import datetime,timezone,timedelta
    from decimal import Decimal
    source=Path(os.environ.get('RESEARCH_AGENT_KNOWLEDGE_ROOT',str(Path(os.environ.get('RESEARCH_AGENT_PAPER_APP_SOURCE',str(project_root()))).parent/'Research_Agent-Knowledge')))
    policy=snapshot();day=datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=9))).date().isoformat()
    db=source/'data/policy-ledger/knowledge.sqlite3';rows=[]
    if db.is_file():
        try:
            with sqlite3.connect(db.as_uri()+'?mode=ro',uri=True,timeout=1) as con:rows=[json.loads(r[0]) for r in con.execute("SELECT payload FROM records WHERE kind='paper_spend'")]
        except (OSError,ValueError,sqlite3.Error):return {'ready':False}
    def value(r):return Decimal(str(r['actual_krw'] if r['status']=='settled' else r['reserved_krw']))
    request=sum((value(r) for r in rows if r['operation_id']==operation_id),Decimal(0))
    daily=sum((value(r) for r in rows if r['day_kst']==day),Decimal(0))
    return {'ready':not any(r['status']=='unknown' for r in rows),
       'remaining_krw':float(min(Decimal(str(policy['per_request_krw']))-request,Decimal(str(policy['daily_krw']))-daily)),
       'api_calls':sum(r['operation_id']==operation_id for r in rows),'committed_krw':str(request)}
