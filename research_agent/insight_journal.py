"""Serialize insight updates across the local UI and execution workers."""
from functools import wraps
from contextlib import contextmanager
import os
import threading
import time
from .paths import competition_memory_dir

_locks={}
_guard=threading.Lock()


@contextmanager
def journal_lock(competition):
    path=competition_memory_dir(competition)/'user_insights.lock'
    with _guard:lock=_locks.setdefault(str(path.resolve()),threading.RLock())
    with lock:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('a+b') as stream:
            if stream.seek(0,2)==0:stream.write(b'0');stream.flush()
            deadline=time.monotonic()+5
            while True:
                try:
                    stream.seek(0)
                    if os.name=='nt':
                        import msvcrt
                        msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
                    else:
                        import fcntl
                        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    break
                except OSError:
                    if time.monotonic()>=deadline:raise
                    time.sleep(.025)
            try:yield
            finally:
                stream.seek(0)
                if os.name=='nt':msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
                else:fcntl.flock(stream,fcntl.LOCK_UN)


def transactional(function):
    @wraps(function)
    def call(first,*args,**kwargs):
        competition=first.get('competition','') if isinstance(first,dict) else first
        with journal_lock(competition):return function(first,*args,**kwargs)
    return call
