"""线程安全的环形日志缓冲，并支持向 SSE 订阅者广播。"""
import collections
import queue
import threading


class LogBus:
    def __init__(self, max_lines=800):
        self._lock = threading.Lock()
        self._lines = collections.deque(maxlen=max_lines)
        self._seq = 0
        self._subscribers = {}

    def log(self, job_id, message, level="info"):
        with self._lock:
            self._seq += 1
            line = {
                "seq": self._seq,
                "job_id": job_id,
                "level": level,
                "ts": time_now(),
                "message": str(message),
            }
            self._lines.append(line)
            subs = list(self._subscribers.get(job_id, ()))
        for q in subs:
            try:
                q.put_nowait(line)
            except Exception:
                pass

    def history(self, job_id=None, after_seq=-1):
        with self._lock:
            items = list(self._lines)
        if job_id is not None:
            items = [x for x in items if x["job_id"] == job_id]
        if after_seq >= 0:
            items = [x for x in items if x["seq"] > after_seq]
        return items

    def subscribe(self, job_id):
        q = queue.Queue(maxsize=2000)
        with self._lock:
            self._subscribers.setdefault(job_id, set()).add(q)
        return q

    def unsubscribe(self, job_id, q):
        with self._lock:
            subs = self._subscribers.get(job_id)
            if subs:
                subs.discard(q)
                if not subs:
                    self._subscribers.pop(job_id, None)


def time_now():
    import time

    return time.time()
