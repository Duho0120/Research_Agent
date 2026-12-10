"""Conservative pre-approval retrieval gate; full sources remain in the store."""
from copy import deepcopy
import json
from .paper_search_context import relevance,encoded_size


def select_packet(project,packet,query_context):
    from research_knowledge.need_workflow import _seal
    from research_knowledge.store import uid
    sources=[];excluded=[]
    query=packet['query']+' '+query_context
    for source in packet.get('sources',[]):
        if source.get('kind') in {'paper_claim','paper_evidence'}:
            match=relevance(query,source.get('text','')+' '+source.get('paper_filename',''))
            if not match['accepted']:
                excluded.append({'id':source['id'],'reason':'질문과 연결되는 근거 부족','matches':match['matches']})
                continue
        sources.append(source)
    history=[];deferred=[]
    ordered=sorted(packet.get('historical_context',[]),key=lambda x:len(relevance(query,json.dumps(x,ensure_ascii=False))['matches']),reverse=True)
    for row in ordered:
        if encoded_size(row)>1600 or len(history)>=4 or encoded_size(history+[row])>4800:
            deferred.append({'id':row.get('id'),'source_kind':row.get('source_kind'),'source_id':row.get('source_id')})
        else:history.append(row)
    if sources==packet.get('sources',[]) and history==packet.get('historical_context',[]):return packet
    result={k:deepcopy(v) for k,v in packet.items() if k!='record_sha256'}
    result.update(id=uid('NP'),sources=sources,historical_context=history,
        retrieval_selection={'excluded_sources':excluded,'deferred_history':deferred,
              'verification':'lexical relevance gate only; paper findings still require source review',
              'full_history_reviewed':not deferred})
    return _seal(project,'need_packet',result)
