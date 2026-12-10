"""Framework-owned, versioned input selection from a complete column catalogue."""
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
from uuid import uuid4

OLD_FRAMEWORK_LOADER_HASHES={
    '240a815383a7a4358e00efffd7fa4bbbdcebe6c805204143b89ec05a5e9e221d',
    '08ad407dd9e7df4129b66db6ee08c1b9e23819f3ba74d8999a6e259de6688b2f',
}


def framework_loader(source):
    digest=hashlib.sha256(source.replace('\r\n','\n').encode('utf-8')).hexdigest()
    current=Path(__file__).with_name('personal_data_loader.py').read_text(encoding='utf-8')
    return digest in OLD_FRAMEWORK_LOADER_HASHES or digest==hashlib.sha256(current.encode('utf-8')).hexdigest()


def catalog_from_manifest(manifest):
    """Headers and small type samples only; no values are persisted in the catalogue."""
    columns={}
    records=manifest['files']
    features=set(manifest['feature_columns'])
    targets={record.get('target',manifest.get('target_column')) for record in records}
    for record in records:
        with Path(record['path']).open(encoding='utf-8-sig',newline='') as stream:
            reader=csv.DictReader(stream);names=reader.fieldnames or []
            samples=[]
            for _,row in zip(range(16),reader):samples.append(row)
        for name in names:
            entry=columns.setdefault(name,{'files_present':0,'types':set()})
            entry['files_present']+=1
            for row in samples:
                value=row.get(name,'')
                if value is None or not str(value).strip():continue
                try:float(value);entry['types'].add('number')
                except (TypeError,ValueError):entry['types'].add('text')
    result={}
    for name,entry in columns.items():
        role='target' if name in targets else 'identifier' if name.casefold() in {'id','sample_id','patient_id','subject_id'} else 'order' if name=='frame_idx' else 'feature' if name in features else 'available'
        result[name]={'role':role,'dtype':'mixed' if len(entry['types'])>1 else next(iter(entry['types']),'unknown'),
                      'files_present':entry['files_present'],'file_count':len(records),
                      'reason':'evaluation target; never an input' if role=='target' else 'selected model input' if role=='feature' else 'available for explicit input selection; not discarded'}
    return {'schema_version':1,'columns':result}


def default_features(columns,target,layout,previous=None):
    previous_features=(previous or {}).get('feature_columns')
    if previous_features:return list(previous_features)
    if layout=='skeleton':
        stems={name[:-2] for name in columns if name.endswith('_x') and name[:-2]+'_y' in columns}
        with_conf={stem for stem in stems if stem+'_conf' in columns}
        if with_conf:stems=with_conf
        return [name for name in columns if any(name==stem+'_'+suffix for stem in stems for suffix in ('x','y','conf'))]
    return [name for name in columns if name!=target and name.casefold() not in {'id','sample_id','patient_id','subject_id'}]


INPUT_INSTRUCTIONS=[
    'Inspect data_profile.data_catalog: it lists all source columns, including currently unused inputs and target/identifier roles.',
    'When a method needs additional existing columns, declare input_requirements={"metadata_columns":[exact column names],"purpose":"why needed"}. The framework will align them to each sample under sample["context"]. Sequence context values are frame-aligned lists; table context values are scalars.',
    'Use metadata for preprocessing context without automatically appending model channels. To deliberately change learned features, also declare feature_columns with the complete intended model-input list.',
    'metadata_columns is the complete intended context-column list. Preserve existing context columns used by the base pipeline unless their removal is an explicit part of this plan. Omitting metadata_columns preserves the current context selection.',
    'Never request target columns as features or context. Keep split membership and labels unchanged. Missing columns or unsupported custom loaders require a prerequisite report, not invented data or an unrelated substitute.',
    'Keep the main research axis unchanged when input binding is only a necessary prerequisite. The framework owns loader updates; do not ask the code writer to bypass its file scope.',
]


def apply_input_requirements(experiment,trial,plan):
    if plan.get('input_requirements') is None:return {'status':'ready','changed':False}
    from .insight_journal import journal_lock
    with journal_lock(experiment):
        return _apply_input_requirements(experiment,trial,plan)


def _apply_input_requirements(experiment,trial,plan):
    """Bind an explicit plan before execution; completed/attempted trials are immutable."""
    requirements=plan.get('input_requirements')
    if requirements is None:return {'status':'ready','changed':False}
    if not isinstance(requirements,dict):raise ValueError('input_requirements must be an object')
    if set(requirements)-{'metadata_columns','feature_columns','purpose'}:raise ValueError('Unsupported input requirement fields')
    from .execution_profile import load_execution_profile,is_personal_profile
    from .paths import competition_dir,trial_dir
    from .personal_trial_context import frozen_context,freeze_context,context_path,comparison_id,digest
    from .personal_experiment import settings_for_planner
    from .trial_artifacts import trial_artifact_exists
    from execution_core.observation import atomic_json
    profile=load_execution_profile(experiment)
    if not is_personal_profile(profile):raise ValueError('Framework input binding is for personal experiments')
    root=Path(profile['project_root']);manifest_path=root/'data/manifest.json';loader_path=root/'data_loader.py'
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    catalog=manifest.get('data_catalog') or catalog_from_manifest(manifest)
    features=requirements.get('feature_columns',manifest['feature_columns'])
    metadata=requirements.get('metadata_columns',(manifest.get('input_contract') or {}).get('metadata_columns',[]))
    for names in (features,metadata):
        if not isinstance(names,list) or any(not isinstance(name,str) for name in names) or len(names)!=len(set(names)):
            raise ValueError('Input columns must be an explicit list of unique names')
    if not features:raise ValueError('Model input features must not be empty')
    for name in features+metadata:
        entry=catalog['columns'].get(name)
        if not entry:raise ValueError('Required input column is not available: '+name)
        if entry['role']=='target':raise ValueError('Target leakage: cannot expose target column '+name)
        if name in features and entry['role']=='identifier':raise ValueError('Identifier cannot be used as a model feature: '+name)
        if entry['files_present']!=entry['file_count']:raise ValueError('Required column is missing in some data files: '+name)
    contract={'schema_version':1,'feature_columns':features,'metadata_columns':metadata,'purpose':str(requirements.get('purpose') or '')}
    contract['id']=digest(contract)
    old_loader=loader_path.read_text(encoding='utf-8')
    if not framework_loader(old_loader):raise ValueError('Customized loader requires an explicit data-loading revision; automatic replacement is disabled')
    if manifest.get('input_contract')==contract:return {'status':'ready','changed':False,'input_contract_id':contract['id']}
    folder=trial_dir(experiment,trial)
    if any(trial_artifact_exists(folder,name) for name in ['metrics.json','workspace_run.json']) or (folder/'internal/execution_observation.json').exists():
        raise ValueError('An executed trial input contract cannot be changed; use the next trial')
    previous=frozen_context(experiment,trial)
    if previous and previous['manifest']!=manifest:raise ValueError('Current data differs from the frozen trial context')
    new_manifest=deepcopy(manifest);new_manifest.update(data_catalog=catalog,input_contract=contract,feature_columns=list(features))
    new_loader=Path(__file__).with_name('personal_data_loader.py').read_text(encoding='utf-8')
    previous_comparison=comparison_id(profile,manifest,old_loader)
    new_profile=deepcopy(previous['profile'] if previous else profile)
    new_profile.update(personal_trial_id=trial,personal_input_contract_id=contract['id'])
    new_profile['model_execution_constraints']=[text for text in new_profile.get('model_execution_constraints',[]) if 'Request a data-loading axis before adding ROI inputs' not in text]
    new_profile['model_execution_constraints'].append('The framework exposes declared input_contract metadata under sample["context"]. Do not read source files in model.py or use targets as input.')
    context=deepcopy(previous['planner_context'] if previous else settings_for_planner(experiment,trial))
    if not context:raise ValueError('A registered personal experiment is required for input binding')
    summary={**context.get('prepared_data',{}),**{key:value for key,value in new_manifest.items() if key!='files'}}
    summary.update(workspace=str(root),file_count=len(new_manifest['files']),metric=new_profile['metric'])
    context['prepared_data']=summary
    context.pop('input_revision',None);context['input_revision']=digest(context)
    archive=root/'data_versions'/('input-contract-'+uuid4().hex[:12]);archive.mkdir(parents=True)
    profile_path=competition_dir(experiment)/'execution_profile.yaml';frozen_path=context_path(experiment,trial)
    summary_path=competition_dir(experiment)/'personal_runtime.json'
    before={path:path.read_bytes() if path.exists() else None for path in [manifest_path,loader_path,profile_path,frozen_path,summary_path]}
    for name,path in [('manifest.json',manifest_path),('data_loader.py',loader_path),('profile.yaml',profile_path),('context.json',frozen_path),('runtime_summary.json',summary_path)]:
        if before[path] is not None:(archive/name).write_bytes(before[path])
    try:
        atomic_json(manifest_path,new_manifest);loader_path.write_text(new_loader,encoding='utf-8')
        frozen=freeze_context(experiment,trial,context,new_profile,new_manifest,new_loader,
                              **({'reference':previous.get('reference_pipeline')} if previous else {}))
        atomic_json(profile_path,frozen['profile'])
        atomic_json(summary_path,summary)
        receipt={'status':'ready','changed':True,'trial_id':trial,'input_contract_id':contract['id'],
                 'metadata_columns':metadata,'feature_columns':features,'archive':str(archive),
                 'evaluation_condition_preserved':previous_comparison==frozen['comparison_id']}
        atomic_json(archive/'binding.json',receipt);atomic_json(folder/'internal/input_binding.json',receipt)
    except Exception:
        for path,value in before.items():
            if value is None:path.unlink(missing_ok=True)
            else:path.write_bytes(value)
        raise
    return receipt
