"""Ordered, observed work only. No plan expansion or progress estimation."""
from copy import deepcopy
from html import escape

NAMES = {'import_loader':'데이터 로더 불러오기','loader_declarations':'데이터·정답 형식 확인',
         'load_train':'학습 데이터 구성','import_model':'모델 코드 불러오기',
         'split':'학습·검증 분할 적용','fit':'모델 학습·전처리 실행',
         'predict_holdout':'검증 데이터 예측','score':'검증 지표 평가',
         'load_test':'대회 테스트 데이터 구성','predict_test':'대회 테스트 예측','test_ids':'대회 테스트 ID 확인'}
LABELS = {'started':'진행 중','running':'진행 중','completed':'완료','failed':'실패',
          'interrupted':'중단','cancelled':'취소','reported':'보고됨'}


def observed_tasks(observation):
    tasks = deepcopy(observation.get('tasks'))
    if tasks is None:
        tasks = [{'task_id':str(event.get('sequence',key)), 'work_id':key,
                  'name':NAMES.get(key,key), 'status':event.get('status'),
                  'observed':event.get('details') or {}, 'started_at':event.get('time',''),
                  'start_sequence':event.get('sequence',0)}
                 for key,event in observation.get('stages',{}).items()]
        tasks.sort(key=lambda item:item['start_sequence'])
        fit=next((task for task in tasks if task['work_id']=='fit'),None)
        if fit:fit['observed'].update(observation.get('training_progress') or {})
    terminal = observation.get('status') != 'running'
    for task in tasks:
        if terminal and task['status'] in {'started','running'}:
            task['status']='interrupted' if observation.get('status') in {'interrupted','paused','stopped','cancelled'} else 'failed'
            task['observed']['error']=(observation.get('last_event',{}).get('details') or {}).get('error') or '실행 종료 전 완료 이벤트가 수집되지 않았습니다.'
    return tasks


def evidence(values):
    from .progress_explanation import evidence_lines
    return '\n'.join(evidence_lines(values))


def render_timeline(observation):
    output=[]
    from .execution_progress_view import _pipeline_summary
    from .progress_explanation import evidence_lines, group_for
    from execution_core.progress_metadata import clean_label_names
    summary=_pipeline_summary(observation)
    actual_model=summary.get('class_name')
    tasks=observed_tasks(observation)
    names=clean_label_names((observation.get('progress_context') or {}).get('class_label_names'))
    fit=next((task for task in reversed(tasks) if task.get('work_id')=='fit'),None)
    granular=[task for task in tasks if (task.get('observed') or {}).get('role') in {'training','preprocess','distribution','weights'}]
    if fit and granular:
        training=next((task for task in reversed(granular) if task['observed'].get('role')=='training'),None)
        if training and training['status']=='completed' and fit['status']=='completed':
            for key in ('fit_seconds','device','parameter_count'):
                if fit['observed'].get(key) is not None:training['observed'][key]=fit['observed'][key]
        preprocessing=next((task for task in reversed(granular) if task['observed'].get('role')=='preprocess'),None)
        if preprocessing and preprocessing['status']=='completed' and fit['observed'].get('preprocessing'):
            preprocessing['observed']['preprocessing']=fit['observed']['preprocessing']
    group=None
    distribution=next((task['observed'].get('class_counts') for task in tasks if task.get('status')=='completed' and (task.get('observed') or {}).get('role')=='distribution'),None)
    for task in tasks:
        status=task['status']
        if status in {'planned','skipped'}:continue
        values=dict(task.get('observed') or {})
        key=task.get('work_id')
        # Keep failure evidence even if a lower-level task normally replaces
        # this wrapper. No active or failed work may disappear as a duplicate.
        if key=='fit' and granular and status=='completed':continue
        if key=='executing' and status=='completed' and any(item.get('work_id')=='score' for item in tasks):continue
        if values.get('role')=='weights' and values.get('class_counts')==distribution:
            values.pop('class_counts',None)
        if values.get('role') in {'csv','sort'}:
            for field in ('input_features','window_size','stride','n_samples','rows_processed'):
                if field!='rows_processed' or values.get('measurement_scope')!='file_operations_total':values.pop(field,None)
        active=status in {'started','running'}
        label=task.get('name') or NAMES.get(task.get('work_id'),task.get('work_id','작업'))
        if key=='coding':label='회차 코드 작업 준비'
        if key=='writing_model' and values.get('code_models'):
            label='·'.join(values.pop('code_models'))+' 모델 코드 작성'
        elif key=='writing_model' and status=='completed' and actual_model:
            values['executed_model']=actual_model
        if key=='fit' and values.get('class_name'):actual_model=values['class_name']
        if task.get('work_id')=='fit' and values.get('epoch') is not None:label='모델 학습'
        if task.get('work_id')=='fit' and actual_model:label=str(actual_model)+' 학습·전처리'
        if values.get('role')=='training' and values.get('model_name'):label=str(values['model_name'])+' 학습'
        suffix=LABELS.get(status,status)
        if values.get('role')=='training' and status=='completed' and values.get('epoch') is not None:
            suffix=f'{values["epoch"]}에포크 학습 완료'
            label=str(values.get('model_name') or label)
        dots='<span data-progress-dots aria-hidden="true">.</span>' if active else ''
        details=evidence_lines(values,names)
        next_group=group_for(task)
        # The outer execution wrapper starts before loading; it does not mean
        # that training has started. Its children determine their own groups.
        if key=='executing':next_group=None
        if next_group and next_group!=group:
            group=next_group
            output.append(f'<span class="progress-group">\n[{escape(group)}]\n</span>')
        detail='\n'.join('  '+line for line in details)
        output.append(f'<span class="progress-task" data-task-id="{escape(task["task_id"])}" data-task-status="{escape(status)}" data-task-source="{escape(task.get("source","framework"))}" title="{escape(str(task.get("started_at","")))}">'
                      f'{escape(label)} {escape(suffix)}{dots}'+(f'\n{escape(detail)}' if detail else '')+'</span>')
    return '<div class="execution-task-timeline">'+'\n'.join(output)+'</div>'
