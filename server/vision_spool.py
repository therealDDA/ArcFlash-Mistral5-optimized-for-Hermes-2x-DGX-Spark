"""Lease-protected image spool on a dedicated non-swappable tmpfs."""
import fcntl
import os
import re
import stat
import tempfile
import time
from contextlib import contextmanager

DIRECTORY = '/run/nemo/vision-tmpfs'

@contextmanager
def directory_lock():
    st = os.lstat(DIRECTORY)
    if not stat.S_ISDIR(st.st_mode) or stat.S_IMODE(st.st_mode) != 0o700 or st.st_uid != os.geteuid():
        raise RuntimeError('invalid vision spool mode or owner')
    with open('/proc/self/mountinfo', encoding='utf-8') as mounts:
        matches = [r.split() for l, r in (x.split(' - ', 1) for x in mounts) if l.split()[4] == DIRECTORY]
    if len(matches) != 1 or matches[0][0] != 'tmpfs' or 'noswap' not in matches[0][2].strip().split(','):
        raise RuntimeError('vision spool requires dedicated noswap tmpfs')
    fd = os.open(DIRECTORY, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def stage(raw, leases):
    with directory_lock():
        f = tempfile.NamedTemporaryFile(dir=DIRECTORY, prefix='nc_img_', suffix='.f32', delete=False)
        leases.append(f)
        fcntl.flock(f, fcntl.LOCK_EX)
    f.write(raw)
    f.flush()
    return f.name


def release(leases):
    for f in leases:
        try:
            os.unlink(f.name)
        except FileNotFoundError:
            pass
        finally:
            f.close()


def reap():
    count = 0
    with directory_lock():
        for name in os.listdir(DIRECTORY):
            if not re.fullmatch(r'nc_img_[a-z0-9_]{8}\.f32', name):
                continue
            path = os.path.join(DIRECTORY, name)
            try:
                fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            except FileNotFoundError:
                continue
            try:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise RuntimeError('invalid spool entry')
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                os.unlink(path)
                count += 1
            finally:
                os.close(fd)
    return count


if __name__ == '__main__':
    while True:
        count = reap()
        if count:
            print(f'reclaimed={count}', flush=True)
        time.sleep(2)
