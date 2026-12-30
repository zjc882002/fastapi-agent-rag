"""单进程内，相同会话串行，不同会话可并发。"""

from contextlib import contextmanager
from threading import Lock
from weakref import WeakValueDictionary

_guard = Lock()                    # 全局锁，保护查找和创建会话锁的过程
_sessions = WeakValueDictionary()  # 按会话 ID 保存锁的弱引用，方便回收不再使用的锁


def session_lock(session_id):
    # 等待者和持有者都保留强引用。最后一个请求结束后弱引用自动清理。
    with _guard:
        lock = _sessions.get(session_id)
        if lock is None:
            lock = Lock()
            _sessions[session_id] = lock
        return lock


@contextmanager
def locked_session(session_id, timeout):
    """同一个会话正在处理上一条消息时，只等到本次请求超时。"""
    lock = session_lock(session_id)
    if not lock.acquire(timeout=timeout):
        raise TimeoutError("等待会话锁超时")
    try:
        yield
    finally:
        lock.release()
