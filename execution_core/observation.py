"""Durable execution evidence. No model calls and no dependency on the app."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
from datetime import datetime, timezone
from uuid import uuid4

PREFIX = 'RESEARCH_AGENT_EXECUTION '
STAGES = {'import_loader':'data_loading', 'loader_declarations':'data_loading',
          'load_train':'data_loading', 'import_model':'model_definition',
          'split':'data_split_cv', 'fit':'training', 'predict_holdout':'validation_prediction',
          'score':'evaluation', 'load_test':'test_inference_output',
          'predict_test':'test_inference_output', 'test_ids':'test_inference_output'}

TASK_NAMES = {'import_loader':'데이터 로더 불러오기', 'loader_declarations':'데이터·정답 형식 확인',
              'load_train':'학습 데이터 구성', 'import_model':'모델 코드 불러오기',
              'split':'학습·검증 분할 적용', 'fit':'모델 학습·전처리 실행',
              'predict_holdout':'검증 데이터 예측', 'score':'검증 지표 평가',
              'load_test':'대회 테스트 데이터 구성', 'predict_test':'대회 테스트 예측',
              'test_ids':'대회 테스트 ID 확인'}


def report_task(task_id, name, status, **observed):
    """Pipeline reporting contract. No output outside an observed execution.

    Emit started before work, running for observed updates and completed/failed
    afterwards. Reuse an id only for updates of that work or its next invocation.
    Values describe measurements/settings actually used, never planned estimates.
    """
    if os.environ.get('RESEARCH_AGENT_OBSERVATION_ENABLED') == '1':
        print(json.dumps({'event':'task_progress','task_id':task_id,'task_name':name,
                          'status':status,'observed':observed},ensure_ascii=False,default=str),flush=True)


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.'+uuid4().hex+'.tmp')
    try:
        temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf-8')
        # Windows readers may briefly deny replacement while the UI polls.
        for retry in range(20):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                if retry==19:raise
                time.sleep(.01)
    finally:
        temporary.unlink(missing_ok=True)


class RunObservation:
    """One append-only trial journal with separate raw logs for each attempt."""
    def __init__(self, trial_directory, *, competition, trial_id, execution_model, plan_reference=None):
        self.trial = Path(trial_directory)
        self.base = self.trial/'internal/execution'
        # Short on purpose: this id becomes a directory name nested under the
        # trial's own (already deep) path, and Windows' ~260-char path limit
        # is real -- a full uuid4 here was enough, combined with a test
        # runner's own temp-dir nesting, to make mkdir() fail below with no
        # exception a caller could see coming, turning a successful trial
        # into "workspace_run_failed" for a reason that had nothing to do
        # with the trial itself.
        self.attempt_id = uuid4().hex[:12]
        self.directory = self.base/self.attempt_id
        self.directory.mkdir(parents=True,exist_ok=False)
        self.events_path = self.base/'events.jsonl'
        self.latest_path = self.trial/'internal/execution_observation.json'
        self.lock = threading.RLock()
        self.last_snapshot = 0.0
        self.sequence = 0
        previous = {}
        try: previous = json.loads(self.latest_path.read_text(encoding='utf-8'))
        except (OSError,ValueError): pass
        self.summary = {'schema_version':1, 'competition':competition, 'trial_id':trial_id,
                        'attempt_id':self.attempt_id,'execution_model':execution_model,'status':'running','owner_pid':os.getpid(),
                        'started_at':now(),'started_unix':time.time(), 'plan_reference':plan_reference or {},
                        'previous_attempt_id':previous.get('attempt_id'), 'stages':{},
                        'framework':{},'model_reported':{},'training_progress':None,
                        'raw_logs':[], 'events_path':str(self.events_path), 'attempt_directory':str(self.directory)}
        self.summary['tasks'] = []
        self.emit('execution','running','attempt_started',details={
            'previous_attempt_status':('interrupted' if previous.get('status')=='running' else previous.get('status'))})

    def emit(self, stage, status, kind='stage', *, details=None, source='framework', task_name=None):
        with self.lock:
            self.sequence += 1
            row = {key:self.summary[key] for key in ('schema_version','competition','trial_id','attempt_id')}
            row.update(sequence=self.sequence,time=now(),stage=stage,stage_id=STAGES.get(stage,stage),
                       status=status,kind=kind,source=source,details=details or {})
            if kind in {'stage','task_progress'}:
                task = self._task(stage, status, row, task_name or TASK_NAMES.get(stage,stage), source)
                row['task_id'] = task['task_id']
                row['task_name'] = task['name']
            if kind=='training_progress':
                task=next((task for task in reversed(self.summary['tasks']) if task['status'] in {'started','running'} and task['source']=='pipeline_report' and task['observed'].get('role')=='training'),None)
                task=task or next((task for task in reversed(self.summary['tasks']) if task['work_id']=='fit'),None)
                if task:
                    task['observed'].update(details or {})
                    task['updated_at']=row['time']
                    row['task_id']=task['task_id']
            with self.events_path.open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(row,ensure_ascii=False,default=str)+'\n'); stream.flush()
            if kind=='stage':
                self.summary['stages'][stage] = row
            if source=='framework' and status=='completed':
                self.summary['framework'][stage] = details or {}
            if kind=='pipeline_summary' and source=='model_report':
                self.summary['model_reported'] = details or {}
                task=next((task for task in reversed(self.summary['tasks']) if task['work_id']=='fit'),None)
                if task:
                    task['observed'].update({key:value for key,value in (details or {}).items() if key in {'preprocessing','class_counts','class_weights','changes'}})
            if kind=='training_progress':
                self.summary['training_progress'] = details or {}
            self.summary['last_event'] = row
            if kind!='training_progress' or time.monotonic()-self.last_snapshot>=.5:
                self.snapshot()
            return row

    def _task(self, key, status, event, name, source):
        tasks = self.summary['tasks']
        previous = next((task for task in reversed(tasks) if task['work_id']==key and task['source']==source),None)
        if previous is None or status=='started':
            if previous and previous['status'] in {'started','running'}:
                previous.update(status='interrupted',finished_at=event['time'])
                previous['observed']['error']='완료 기록 없이 같은 작업이 다시 시작되었습니다.'
            occurrence = sum(task['work_id']==key and task['source']==source for task in tasks)+1
            previous = {'task_id':f'{self.attempt_id}:{source}:{key}:{occurrence}', 'work_id':key,
                        'name':name, 'source':source, 'status':status,'started_at':event['time'] if status in {'started','running'} else None, 'observed_at':event['time'],
                        'start_sequence':event['sequence'],'observed':{}}
            tasks.append(previous)
        previous.update(status=status,updated_at=event['time'],sequence=event['sequence'])
        previous['observed'].update(event['details'])
        if name: previous['name']=name
        if status not in {'started','running'}: previous['finished_at']=event['time']
        return previous

    def snapshot(self):
        with self.lock:
            atomic_json(self.directory/'summary.json',self.summary)
            atomic_json(self.latest_path,self.summary)
            self.last_snapshot = time.monotonic()

    def ingest(self, line, stream):
        try:
            if line.startswith(PREFIX):
                value = json.loads(line[len(PREFIX):])
                self.emit(value['stage'],value['status'],details=value.get('details'))
            else:
                value = json.loads(line)
                event = value.get('event') if isinstance(value,dict) else None
                if event=='task_progress':
                    status=value.get('status')
                    if status not in {'started','running','completed','failed','interrupted','cancelled'}:return
                    key=str(value['task_id'])[:160];name=str(value['task_name'])[:240]
                    details=value.get('observed') or {}
                    if not isinstance(details,dict):return
                    self.emit(key,status,'task_progress',source='pipeline_report',task_name=name,details=details)
                    return
                if event=='prediction_format_check':
                    current=next((task for task in reversed(self.summary['tasks']) if task['status'] in {'started','running'} and task['observed'].get('role')=='prediction_check'),None)
                    self.emit(current['work_id'] if current else 'model_prediction_check','completed','task_progress',source='pipeline_report',task_name=current['name'] if current else '학습 샘플 예측 형식 점검',details={k:v for k,v in value.items() if k!='event'})
                if event in {'pipeline_summary','training_progress','prediction_format_check'}:
                    self.emit('fit' if event!='prediction_format_check' else 'model_prediction_check',
                              'reported',event,source='model_report',
                              details={key:item for key,item in value.items() if key!='event'})
        except (ValueError,KeyError,TypeError):
            # Unrecognized output stays intact in the raw log, never a made-up event.
            return

    def finish(self, status, **details):
        progress=self.summary.get('training_progress')
        training=next((task for task in reversed(self.summary['tasks']) if task['observed'].get('role')=='training'),None)
        training=training or next((task for task in reversed(self.summary['tasks']) if task['work_id']=='fit'),None)
        if training and progress:training['observed'].update(progress)
        terminal = 'interrupted' if status in {'interrupted','paused','stopped','cancelled'} else 'failed'
        reason = details.get('error') or {'timeout':'실행 제한 시간 초과','child_process':'실행 프로세스 비정상 종료'}.get(details.get('failed_stage')) or details.get('failed_stage') or ', '.join(details.get('issues') or [])
        if details.get('failed_stage')=='timeout':reason='실행 제한 시간 초과' + (' · '+str(details['error']) if details.get('error') else '')
        for task in list(self.summary['tasks']):
            if task['status'] in {'started','running'}:
                self.emit(task['work_id'],terminal,'task_progress',source=task['source'],task_name=task['name'],
                          details={'error':reason or ('실행 종료 전 완료 이벤트가 수집되지 않았습니다.' if status=='completed' else '실행이 종료되었습니다.')})
        if status=='completed' and details.get('cv_score') is not None and not any(task['work_id']=='score' for task in self.summary['tasks']):
            self.emit('score','completed',details={key:details[key] for key in ('metric','cv_score') if details.get(key) is not None})
        self.summary.update(status=status,finished_at=now())
        self.emit('execution',status,'attempt_finished',details=details)
        self.snapshot()
        return {'attempt_id':self.attempt_id,'summary_path':str(self.latest_path),
                'attempt_summary_path':str(self.directory/'summary.json'),'events_path':str(self.events_path),
                'raw_logs':self.summary['raw_logs']}

    def capture(self, command, *, cwd, shell=False, timeout=None, name='contract'):
        """Drain both pipes concurrently; flush raw bytes and recognized events live."""
        stdout_path=self.directory/(name+'.stdout.log'); stderr_path=self.directory/(name+'.stderr.log')
        self.summary['raw_logs'].append({'stage':name,'stdout':str(stdout_path),'stderr':str(stderr_path)})
        self.snapshot()
        environment=dict(os.environ,PYTHONUNBUFFERED='1',PYTHONIOENCODING='utf-8')
        process=subprocess.Popen(command,cwd=cwd,shell=shell,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                                 env=environment,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),
                                 **({'start_new_session':True} if os.name!='nt' else {}))
        failures=[]
        def drain(pipe,path,channel):
            pending=b''
            try:
                with path.open('wb') as stream:
                    while chunk:=pipe.read1(65536):
                        stream.write(chunk);stream.flush()
                        pending+=chunk
                        while b'\n' in pending:
                            line,pending=pending.split(b'\n',1)
                            if len(line)<=1024*1024:
                                try:self.ingest(line.decode('utf-8',errors='replace').strip(),channel)
                                except OSError as error:
                                    # A transient journal error must not close the
                                    # child's pipe and break its next print().
                                    if str(error) not in failures:failures.append(str(error))
                        if len(pending)>1024*1024: pending=b''
                    if pending:self.ingest(pending.decode('utf-8',errors='replace').strip(),channel)
            except Exception as error: failures.append(str(error))
            finally: pipe.close()
        threads=[threading.Thread(target=drain,args=(process.stdout,stdout_path,'stdout'),daemon=True),
                 threading.Thread(target=drain,args=(process.stderr,stderr_path,'stderr'),daemon=True)]
        for thread in threads:thread.start()
        timed_out=False
        try: process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out=True
            if os.name=='nt':
                try: subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],capture_output=True,
                                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),timeout=10)
                except (OSError,subprocess.TimeoutExpired): process.kill()
            else:
                try: os.killpg(process.pid,signal.SIGKILL)
                except ProcessLookupError: pass
            if process.poll() is None:process.kill()
            process.wait()
        for thread in threads:thread.join(timeout=5)
        if failures:self.emit('logging','failed','observation_error',details={'errors':failures})
        def tail(path):
            if not path.exists():return ''
            with path.open('rb') as stream:
                stream.seek(max(0,path.stat().st_size-8000));return stream.read().decode('utf-8',errors='replace')
        return {'returncode':process.returncode,'timed_out':timed_out,'stdout_path':str(stdout_path),
                'stderr_path':str(stderr_path),'stdout_tail':tail(stdout_path),'stderr_tail':tail(stderr_path)}


class ChildObservation:
    """Only the framework wrapper emits confirmed stage evidence."""
    def __init__(self,directory):
        self.directory=Path(directory) if directory else None

    def stage(self,stage,status,**details):
        if self.directory:
            import sys
            print(PREFIX+json.dumps({'stage':stage,'status':status,'details':details},ensure_ascii=False,default=str),
                  file=sys.__stdout__,flush=True)

    def json(self,name,value):
        if self.directory:atomic_json(self.directory/name,value)

    def split(self,train,holdout,*,group_key,strategy,seed,ratio,fingerprint):
        import csv
        def groups(samples):
            return sorted({str(sample[group_key]) for sample in samples}) if group_key else None
        train_groups=groups(train); holdout_groups=groups(holdout)
        overlap=sorted(set(train_groups)&set(holdout_groups)) if group_key else None
        manifest={'strategy':strategy,'seed':seed,'ratio':ratio,'fingerprint':fingerprint,
                  'n_train':len(train),'n_holdout':len(holdout),'group_key':group_key,
                  'train_groups':train_groups,'holdout_groups':holdout_groups,'overlapping_groups':overlap,
                  'group_check':'passed' if overlap==[] else ('failed' if overlap else 'not_checked')}
        self.json('split_manifest.json',manifest)
        if self.directory:
            with (self.directory/'sample_assignments.csv').open('w',encoding='utf-8',newline='') as stream:
                writer=csv.writer(stream);writer.writerow(['sample_id','split','group'])
                for split,samples in [('train',train),('holdout',holdout)]:
                    for sample in samples:writer.writerow([sample['id'],split,sample.get(group_key,'')])
        return manifest

    def predictions(self,holdout,predictions,label_keys):
        if not self.directory:return
        import csv,math
        with (self.directory/'validation_predictions.csv').open('w',encoding='utf-8',newline='') as output, \
             (self.directory/'prediction_format_check.csv').open('w',encoding='utf-8',newline='') as checks:
            writer=csv.writer(output);writer.writerow(['sample_id','label_key','truth','prediction'])
            check=csv.writer(checks);check.writerow(['sample_id','status','issues'])
            for sample,prediction in zip(holdout,predictions):
                issues=[]
                if not isinstance(prediction,dict):issues.append('prediction_not_dict')
                elif set(prediction)!=set(label_keys):issues.append('prediction_keys_differ')
                for key in label_keys:
                    value=prediction.get(key) if isinstance(prediction,dict) else None
                    if isinstance(value,float) and not math.isfinite(value):issues.append('nonfinite:'+key)
                    writer.writerow([sample['id'],key,json.dumps(sample[key],ensure_ascii=False,default=str),
                                     json.dumps(value,ensure_ascii=False,default=str)])
                check.writerow([sample['id'],'passed' if not issues else 'failed',';'.join(issues)])

    @staticmethod
    def model(fitted):
        model=fitted.get('model') if isinstance(fitted,dict) and 'model' in fitted else fitted
        details={'class_name':type(model).__name__,'module':type(model).__module__,
                 'evidence':'fit_returned_model' if model is not fitted else 'fit_returned_object'}
        if isinstance(fitted,dict) and fitted.get('device') is not None:details['device']=str(fitted['device'])
        try:
            parameter=next(iter(model.parameters()))
            if type(parameter).__module__.split('.')[0]=='torch':
                details['device']=str(parameter.device)
                details['device_source']='model_parameters'
        except Exception:pass
        details['parameter_count']=ChildObservation._parameter_count(model)
        return details

    @staticmethod
    def environment(fitted):
        import platform
        details=ChildObservation.model(fitted)
        jetson=False
        if platform.system()=='Linux':
            try:
                jetson=Path('/etc/nv_tegra_release').is_file() or 'jetson' in Path('/proc/device-tree/model').read_text(errors='replace').lower()
            except OSError:pass
        return {'device':details.get('device') if details.get('device_source')=='model_parameters' else None,
                'device_source':details.get('device_source'),'system':platform.system(),'machine':platform.machine(),'jetson':jetson}

    @staticmethod
    def _parameter_count(model):
        # Works for the common case (a torch.nn.Module) without importing
        # torch -- model.parameters() either exists and behaves that way or
        # it doesn't, and either way an unmeasurable model stays unmeasured
        # rather than reporting a wrong number for a different model shape.
        try:
            return int(sum(parameter.numel() for parameter in model.parameters()))
        except Exception:
            return None

    @staticmethod
    def peak_memory_bytes():
        """Best-effort, stdlib-only, and never allowed to disturb a real run:
        every path here is wrapped so a platform this hasn't been tried on
        yet reports unmeasured instead of raising out of the child process."""
        try:
            import resource
            import sys
            usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return usage if sys.platform == 'darwin' else usage * 1024
        except Exception:
            pass
        try:
            import ctypes

            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong),
                    ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                    ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                    ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t),
                ]

            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
            # Both signatures must be explicit: GetCurrentProcess()'s real
            # return is a 64-bit pseudo-handle (-1, i.e. all bits set), and
            # ctypes' default restype (c_int) truncates/sign-mangles it on a
            # 64-bit process, which makes the call below fail silently.
            ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(_ProcessMemoryCounters), ctypes.c_ulong,
            ]
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return int(counters.PeakWorkingSetSize)
        except Exception:
            pass
        return None
