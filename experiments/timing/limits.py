"""Wall-time and resident-memory limits of one fit (2 hours and 10 GiB in the timing study)."""
from contextlib import contextmanager
import os
import signal
import threading

import psutil


class LimitReached(Exception):
    """A fit reached the wall-time limit ("time_limit") or the memory limit ("memory_limit")."""


def _interrupt(signum, frame):
    raise RuntimeError("memory_limit" if signum == signal.SIGUSR1 else "time_limit")


@contextmanager
def limits(seconds, gib):
    """Interrupt the enclosed fit when it exceeds `seconds` of wall time or `gib` GiB of resident memory."""
    process, done = psutil.Process(), threading.Event()

    def watch():
        while not done.wait(.025):
            if process.memory_info().rss > gib * (1 << 30):
                os.kill(os.getpid(), signal.SIGUSR1)
                return

    previous = {s: signal.signal(s, _interrupt) for s in (signal.SIGUSR1, signal.SIGALRM)}
    signal.setitimer(signal.ITIMER_REAL, seconds)
    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        yield
    except (RuntimeError, SystemError) as error:
        # Numba rethrows an exception raised by the signal handler inside compiled code as SystemError.
        cause = error.__cause__ or error.__context__ if isinstance(error, SystemError) else error
        if str(cause) in ("time_limit", "memory_limit"):
            raise LimitReached(str(cause)) from error
        raise
    except TimeoutError as error:  # the CINE seed enumeration stops itself after two hours
        raise LimitReached("time_limit") from error
    except (MemoryError, OverflowError) as error:  # allocation failure or CINE seed index overflow
        raise LimitReached("memory_limit") from error
    finally:
        done.set()
        watcher.join()
        signal.setitimer(signal.ITIMER_REAL, 0.)
        for s, handler in previous.items():
            signal.signal(s, handler)
