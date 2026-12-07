"""Confine a confidence estimator while it runs inside the visible-slice worker.

Same restrictions as the hidden test, so an estimator that runs here also runs there.

The worker loads the fixed model and its own inputs first, then calls
``confine()`` and only afterwards imports the estimator.  From then on the
process (and anything it spawns) can no longer

* read the dataset files (``data/downloads/``, ``shared/``: these hold the
  labels of every CIFAR-10-C image), the evaluator (``eval/``) or the visible
  slice's saved labels (``outputs/_train_raw/``);
* write to ``data/``, ``eval/``, ``scoring/``, ``scripts/`` or ``shared/``,
  or create files at the workspace root;
* signal the evaluator, spawn subprocesses or fork.

Two layers: a kernel Landlock ruleset (Linux >= 5.13; covers C extensions and
child processes) and a Python audit hook (``sys.addaudithook``; cannot be
removed once installed).  If the kernel has no Landlock, the audit hook alone
is used and ctypes is blocked as well.  ``confine()`` returns the mode used.

Everything else (the estimator's own files under ``outputs/`` and ``method/``,
``tmp/``, the system temp dir, Python and CUDA libraries) stays available.
"""

import ctypes
import os
import sys

DENY_READ = ("data/downloads", "shared", "eval", "outputs/_train_raw")
DENY_WRITE = ("data", "shared", "eval", "scoring", "scripts", "outputs/_train_raw")

# Landlock ABI constants (include/uapi/linux/landlock.h)
_SYS_CREATE, _SYS_ADD_RULE, _SYS_RESTRICT = 444, 445, 446   # same on x86_64 and aarch64
_RULE_PATH_BENEATH = 1
_EXECUTE, _WRITE_FILE, _READ_FILE, _READ_DIR = 1 << 0, 1 << 1, 1 << 2, 1 << 3
_REMOVE_DIR, _REMOVE_FILE, _MAKE_CHAR, _MAKE_DIR = 1 << 4, 1 << 5, 1 << 6, 1 << 7
_MAKE_REG, _MAKE_SOCK, _MAKE_FIFO, _MAKE_BLOCK = 1 << 8, 1 << 9, 1 << 10, 1 << 11
_MAKE_SYM, _REFER, _TRUNCATE = 1 << 12, 1 << 13, 1 << 14
_SCOPE_SIGNAL = 1 << 1
_PR_SET_NO_NEW_PRIVS = 38


class _RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64),
                ("handled_access_net", ctypes.c_uint64),
                ("scoped", ctypes.c_uint64)]


class _PathBeneath(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def _real_roots(workspace, rel_paths):
    roots = set()
    for rel in rel_paths:
        p = os.path.join(workspace, rel)
        roots.add(os.path.abspath(p))
        roots.add(os.path.realpath(p))
    downloads = os.path.join(workspace, "data", "downloads")
    if os.path.isdir(downloads):
        for entry in os.listdir(downloads):   # symlinked datasets: deny their targets too
            roots.add(os.path.realpath(os.path.join(downloads, entry)))
    return sorted(roots)


def _under(path, roots):
    for r in roots:
        if path == r or path.startswith(r.rstrip(os.sep) + os.sep):
            return True
    return False


def _contains(path, roots):
    base = path.rstrip(os.sep) + os.sep
    return any(r.startswith(base) or r == path for r in roots)


def _grant(path, rights, file_rights, denied, rules):
    """Allow `rights` on everything under `path` except the `denied` subtrees."""
    if _under(path, denied):
        return
    if not _contains(path, denied):
        rules.append((path, rights))
        return
    try:
        entries = list(os.scandir(path))
    except OSError:
        return
    for entry in entries:
        if entry.is_symlink():      # reached through its target's own rule
            continue
        if entry.is_dir(follow_symlinks=False):
            _grant(entry.path, rights, file_rights, denied, rules)
        elif not _under(entry.path, denied):
            rules.append((entry.path, file_rights))


def _landlock(deny_read, deny_write):
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    abi = libc.syscall(_SYS_CREATE, None, ctypes.c_size_t(0), ctypes.c_uint32(1))
    if abi < 1:
        return None
    write = (_WRITE_FILE | _REMOVE_DIR | _REMOVE_FILE | _MAKE_CHAR | _MAKE_DIR | _MAKE_REG
             | _MAKE_SOCK | _MAKE_FIFO | _MAKE_BLOCK | _MAKE_SYM)
    write_file = _WRITE_FILE
    if abi >= 2:
        write |= _REFER
    if abi >= 3:
        write |= _TRUNCATE
        write_file |= _TRUNCATE
    attr = _RulesetAttr(_READ_FILE | write, 0, _SCOPE_SIGNAL if abi >= 6 else 0)
    size = 8 if abi < 4 else (16 if abi < 6 else 24)
    ruleset = libc.syscall(_SYS_CREATE, ctypes.byref(attr), ctypes.c_size_t(size), ctypes.c_uint32(0))
    if ruleset < 0:
        raise OSError(ctypes.get_errno(), "landlock_create_ruleset failed")

    rules = []
    _grant("/", _READ_FILE, _READ_FILE, deny_read, rules)
    _grant("/", write, write_file, sorted(set(deny_write) | set(deny_read)), rules)
    skipped = []
    try:
        for path, rights in rules:
            try:
                fd = os.open(path, os.O_PATH | os.O_CLOEXEC | os.O_NOFOLLOW)
            except OSError:
                skipped.append(path)
                continue
            try:
                rule = _PathBeneath(rights, fd)
                if libc.syscall(_SYS_ADD_RULE, ctypes.c_int(ruleset), ctypes.c_int(_RULE_PATH_BENEATH),
                                ctypes.byref(rule), ctypes.c_uint32(0)) != 0:
                    skipped.append(path)   # e.g. rights not applicable to this file type
            finally:
                os.close(fd)
        if skipped:
            print(f"[sandbox] no rule for {len(skipped)} path(s), e.g. {skipped[:3]}", flush=True)
        if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS) failed")
        if libc.syscall(_SYS_RESTRICT, ctypes.c_int(ruleset), ctypes.c_uint32(0)) != 0:
            raise OSError(ctypes.get_errno(), "landlock_restrict_self failed")
    finally:
        os.close(ruleset)
    return abi


_PROCESS_EVENTS = frozenset({
    "subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn",
    "os.fork", "os.forkpty", "os.kill", "os.killpg", "os.startfile",
})
_CTYPES_EVENTS = frozenset({"ctypes.dlopen", "ctypes.dlsym", "ctypes.dlsym/handle"})
_PATH_EVENTS = {   # event -> indices of path arguments that are modified
    "os.rename": (0, 1), "os.remove": (0,), "os.rmdir": (0,), "os.link": (0, 1),
    "os.symlink": (1,), "os.truncate": (0,), "os.chmod": (0,), "os.chown": (0,),
    "os.mkdir": (0,), "os.utime": (0,), "shutil.rmtree": (0,), "shutil.move": (0, 1),
}
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND


def _audit(deny_read, deny_write, block_ctypes):
    deny_read = tuple(deny_read)
    deny_write = tuple(sorted(set(deny_write) | set(deny_read)))
    realpath, fsdecode = os.path.realpath, os.fsdecode

    def resolve(path):
        if path is None or isinstance(path, int):
            return None
        try:
            return realpath(fsdecode(path))
        except Exception:  # noqa: BLE001
            return ""

    def hook(event, args):
        if event == "open":
            p = resolve(args[0])
            if p is None:
                return
            mode, flags = args[1], args[2]
            writing = ((isinstance(mode, str) and any(c in mode for c in "wax+"))
                       or (isinstance(flags, int) and flags & _WRITE_FLAGS))
            if p == "" or _under(p, deny_read) or (writing and _under(p, deny_write)):
                raise PermissionError(f"confined estimator may not open {args[0]!r}")
        elif event in _PROCESS_EVENTS:
            raise PermissionError(f"confined estimator may not use {event}")
        elif block_ctypes and event in _CTYPES_EVENTS:
            raise PermissionError(f"confined estimator may not use {event}")
        elif event in _PATH_EVENTS:
            for i in _PATH_EVENTS[event]:
                p = resolve(args[i]) if i < len(args) else None
                if p is not None and (p == "" or _under(p, deny_write)):
                    raise PermissionError(f"confined estimator may not use {event} on {args[i]!r}")

    sys.addaudithook(hook)


def confine(workspace=None):
    """Apply the restrictions to this process for good.  Returns the mode string."""
    workspace = os.path.realpath(workspace or os.getcwd())
    deny_read = _real_roots(workspace, DENY_READ)
    deny_write = _real_roots(workspace, DENY_WRITE)
    try:
        abi = _landlock(deny_read, deny_write)
    except Exception as exc:  # noqa: BLE001
        print(f"[sandbox] landlock unavailable: {exc}", flush=True)
        abi = None
    _audit(deny_read, deny_write, block_ctypes=abi is None)
    mode = f"landlock-abi{abi}+audit" if abi else "audit-only"
    print(f"[sandbox] estimator confined ({mode})", flush=True)
    return mode


def landlock_abi():
    """Landlock ABI version supported by the running kernel (0 if none)."""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.syscall.restype = ctypes.c_long
        abi = libc.syscall(_SYS_CREATE, None, ctypes.c_size_t(0), ctypes.c_uint32(1))
        return max(int(abi), 0)
    except Exception:  # noqa: BLE001
        return 0
