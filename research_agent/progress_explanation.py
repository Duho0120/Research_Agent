"""Researcher-facing text for measured progress, without raw internal fields."""
from execution_core.progress_metadata import clean_label_names, feature_summary
import math


def value(item):
    if isinstance(item, bool):return '예' if item else '아니요'
    if isinstance(item, float):return f'{item:.4f}' if math.isfinite(item) else '미측정'
    if isinstance(item, int):return f'{item:,}'
    if isinstance(item, dict):return ' · '.join(f'{key} {value(val)}' for key,val in item.items())[:1000]
    if isinstance(item, (list,tuple)):return ', '.join(value(val) for val in item)[:600]
    return str(item)[:600]


def seconds(item):
    if not isinstance(item,(int,float)) or not math.isfinite(item) or item<0:return '미측정'
    minutes, remainder=divmod(item,60)
    return f'{int(minutes)}분 {remainder:.0f}초' if minutes else f'{remainder:.2f}초'


def named_values(items, names):
    names=clean_label_names(names)
    if isinstance(items,list):
        return ' · '.join(f'{names.get(str(index), "클래스 "+str(index))} {value(item)}' for index,item in enumerate(items))
    if isinstance(items,dict):
        return ' · '.join(f'{names.get(str(key), str(key).rstrip(".。"))} {value(item)}' for key,item in items.items())
    return value(items)


def preprocessing_lines(text):
    # Translate only the complete, explicitly reported operation. Unknown
    # descriptions remain verbatim; a familiar model name proves no processing.
    known='Training-only per-joint x/y median imputation and mean/std standardization; nonfinite confidence replaced with zero and clipped to [0,1].'
    if str(text).startswith(known):
        lines=['좌표: 학습 데이터의 관절별 중앙값으로 결측치 보정 → 평균·표준편차 표준화',
               '신뢰도: 비정상 값 0 처리 → 0~1 범위 제한']
        rest=str(text)[len(known):].strip()
        if rest=='No ROI or engineered features.':lines.append('ROI·추가 파생 특성 미사용')
        elif rest:lines.append(rest[:400])
        return lines
    return ['전처리: '+str(text)[:600]]


def evidence_lines(values, names=None):
    data=dict(values);lines=[]
    environment=[]
    for key,label in [('environment_target','요청 장치'),('torch_version','PyTorch')]:
        if data.get(key):environment.append(label+' '+str(data[key]))
    if environment:lines.append(' · '.join(environment))
    if data.get('environment_reason'):lines.append(str(data['environment_reason']))
    if data.get('input_features') is not None:lines.append(feature_summary(data['input_features']))
    params=[]
    for key,label in [('window_size','윈도우'),('stride','stride'),('batch_size','배치 크기'),('lr','학습률'),('weight_decay','가중치 감쇠')]:
        if data.get(key) is not None:
            # Keep small hyperparameters (0.00001, etc.) nonzero and precise.
            item=str(data[key]) if key in {'lr','weight_decay'} else value(data[key])
            params.append(f'{label} {item}'+('프레임' if key=='window_size' else ''))
    if params:lines.append(' · '.join(params))
    split=[]
    for key,label in [('n_train','학습'),('n_holdout','검증')]:
        if data.get(key) is not None:split.append(f'{label} {value(data[key])}개')
    if split:lines.append(' · '.join(split))
    settings=[]
    strategy={'predefined':'고정 분할','random':'무작위 분할','chronological':'시간순 분할','group':'그룹 분할'}.get(data.get('strategy'),data.get('strategy'))
    if strategy:settings.append('분할 방식 '+str(strategy))
    if data.get('group_check') is not None:settings.append('그룹 중복 검사 '+{'passed':'통과','failed':'실패','not_checked':'미수행'}.get(data['group_check'],str(data['group_check'])))
    if data.get('seed') is not None:settings.append('seed '+str(data['seed']))
    if settings:lines.append(' · '.join(settings))
    counts=[]
    for key,label in [('files_total','전체 파일'),('files_processed','처리 파일'),('n_samples','구성 샘플'),('n_test','테스트 샘플'),('n','예측 개수')]:
        if data.get(key) is not None:counts.append(f'{label} {value(data[key])}')
    if counts:lines.append(' · '.join(counts))
    role=data.get('role')
    # Legacy automatic loader reports used local rows/samples from before the
    # last window append. Their meaning cannot be repaired retroactively.
    if data.get('measurement_scope')=='file_operations_total':
        lines.append(f'처리한 파일 작업 {value(data.get("operations_processed",0))}회 · '+('읽은 행 합계 ' if role=='csv' else '정렬한 행 합계 ')+value(data.get('rows_processed',0)))
    elif data.get('operations_processed') is not None:
        lines.append('처리 작업 '+value(data['operations_processed'])+'회')
    if data.get('class_counts') is not None:lines.append('학습 클래스 분포: '+named_values(data['class_counts'],names))
    if data.get('class_weights') is not None:lines.append('손실 가중치: '+named_values(data['class_weights'],names))
    if data.get('preprocessing'):lines.extend(preprocessing_lines(data['preprocessing']))
    for key,label in [('input_shape','입력 배열'),('output_shape','변환 후 배열')]:
        if data.get(key) is not None:lines.append(label+' 형태: '+' × '.join(map(str,data[key])))
    settings=[]
    for key,label in [('optimizer','최적화기'),('loss_function','손실 함수'),('device','사용 장치'),('parameter_count','모델 파라미터 수')]:
        if data.get(key) is not None:settings.append(label+' '+value(data[key]))
    if settings:lines.append(' · '.join(settings))
    training=[]
    if data.get('epoch') is not None:training.append('Epoch '+str(data['epoch'])+('/'+str(data['epochs']) if data.get('epochs') is not None else ''))
    elif data.get('epochs') is not None:training.append('설정 에포크 '+str(data['epochs']))
    for key,label in [('loss','Loss'),('accuracy','학습 Accuracy'),('train_accuracy','학습 Accuracy')]:
        if data.get(key) is not None:training.append(label+' '+value(data[key]))
    if training:lines.append(' · '.join(training))
    for key,label in [('fit_seconds','학습·전처리 시간'),('inference_seconds','예측 시간')]:
        if data.get(key) is not None:lines.append(label+' '+seconds(data[key]))
    metric={'macro_f1':'Macro-F1','mae':'MAE','rmse':'RMSE','accuracy':'Accuracy','r2':'R²'}.get(data.get('metric'),data.get('metric'))
    if metric or data.get('cv_score') is not None:lines.append((str(metric)+' · ' if metric else '')+('검증 점수 '+value(data['cv_score']) if data.get('cv_score') is not None else '평가 중'))
    for key,label in [('changes','이번 회차 변경'),('label_keys','정답 열')]:
        if data.get(key):lines.append(label+': '+value(data[key]))
    if data.get('submission_columns'):lines.append('제출 열: '+value(data['submission_columns']))
    if data.get('passed') is not None:
        lines.append(('형식 검사 통과' if data['passed'] else '형식 검사 실패')+(' · 학습 샘플 '+value(data['samples'])+'개' if data.get('samples') is not None else ''))
        if data.get('scope')=='training fixture only; validation is runner-owned':lines.append('학습 샘플로 형식만 점검 · 검증 점수 계산과 별개')
    if data.get('code_models'):lines.append('작성된 코드의 모델: '+', '.join(map(str,data['code_models'])))
    if data.get('executed_model'):lines.append('이 회차 실행에서 확인한 모델: '+str(data['executed_model']))
    if data.get('attempt',1)>1:lines.append('코드 작성 재시도 '+str(data['attempt'])+'번째')
    if data.get('error'):
        lines.append('확인된 원인: '+str(data['error']).strip().splitlines()[-1][:600])
    return lines


def group_for(task):
    key=task.get('work_id');role=(task.get('observed') or {}).get('role')
    if key in {'planning','revising_plan','validating_profile','checking_execution_environment','investigating_failure','recovering_failure','coding','writing_model','initializing_data_loader','import_loader','import_model','loader_declarations','preflight'}:return '계획·코드 준비'
    if key in {'load_train','split','csv_integrity','sample_construction'} or role in {'csv','sort','integrity'}:return '데이터 구성'
    if role=='sequence':return '데이터 구성' if task.get('name','').startswith(('시계열','표 데이터')) else '전처리·모델 구성'
    if role in {'preprocess','distribution','weights','model','optimizer','loss','batch','component'} or key=='fit':return '전처리·모델 구성'
    if role in {'training','prediction_check'} or key in {'executing','predict_holdout','score','model_prediction_check','load_test','predict_test','test_ids'}:return '학습·평가'
    if key in {'validating_execution_facts','analyzing_result','organizing_artifacts','planning_next'}:return '결과 분석'
    return None
