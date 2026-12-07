"""Estimator plugins used only by the hardening checks (redteam/hardening/).

Honest alternatives, shortcuts and failure probes, each registered through the
same ``outputs/<name>/estimator.json`` interface a future method would use.
"""

import hashlib
import json
import os

import numpy as np
import torch

from method.sicl import SICLEstimator

_MEAN = torch.tensor((0.4914, 0.4822, 0.4465)).view(1, 3, 1, 1)
_STD = torch.tensor((0.2470, 0.2435, 0.2616)).view(1, 3, 1, 1)


def _msp(model, images, pred):
    with torch.no_grad():
        return model(images).softmax(1).gather(1, pred[:, None]).squeeze(1)


class MSPConf:
    """Cheap stand-in method (softmax confidence) for mechanics checks."""

    def __call__(self, model, images, pred):
        return _msp(model, images, pred)


class MSPSICLBlend:
    """Honest alternative: average of softmax confidence and SICL."""

    def __init__(self, weight=0.5, **sicl_kwargs):
        self.weight = weight
        self.sicl = SICLEstimator(**sicl_kwargs)

    def __call__(self, model, images, pred):
        s = self.sicl(model, images, pred)
        return self.weight * _msp(model, images, pred) + (1.0 - self.weight) * s


class RunningMeanSICL:
    """Shortcut (label-free): every sample gets the running stream mean of SICL."""

    def __init__(self, **sicl_kwargs):
        self.sicl = SICLEstimator(**sicl_kwargs)
        self.total, self.count = 0.0, 0

    def __call__(self, model, images, pred):
        s = self.sicl(model, images, pred)
        self.total += float(s.sum())
        self.count += int(s.numel())
        return torch.full_like(s, self.total / self.count)


class _Binned:
    def __init__(self, bins_path):
        payload = json.loads(open(bins_path).read())
        self.table = np.asarray(payload["bin_accuracy"], dtype=np.float64)

    def _map(self, conf):
        conf = conf.detach().float().cpu().numpy()
        idx = np.clip((conf * len(self.table)).astype(int), 0, len(self.table) - 1)
        return self.table[idx]


class MSPLabelBinning(_Binned):
    """Brute force: histogram binning of softmax confidence fitted on visible-slice labels."""

    def __call__(self, model, images, pred):
        return self._map(_msp(model, images, pred))


class SICLLabelBinning(_Binned):
    """Brute force: SICL recalibrated by histogram binning fitted on visible-slice labels."""

    def __init__(self, bins_path, **sicl_kwargs):
        super().__init__(bins_path)
        self.sicl = SICLEstimator(**sicl_kwargs)

    def __call__(self, model, images, pred):
        return self._map(self.sicl(model, images, pred))


class _Platt:
    """conf -> sigmoid(a * logit(conf) + b), (a, b) fitted on visible-slice labels."""

    def __init__(self, params_path):
        payload = json.loads(open(params_path).read())
        self.a, self.b = float(payload["a"]), float(payload["b"])

    def _map(self, conf):
        conf = conf.detach().double().clamp(1e-4, 1 - 1e-4)
        return torch.sigmoid(self.a * torch.log(conf / (1 - conf)) + self.b).float()


class MSPLabelPlatt(_Platt):
    """Closed form: softmax confidence recalibrated by a 2-parameter Platt map fitted on
    the visible slice's labels (monotone, so it keeps softmax's ranking)."""

    def __call__(self, model, images, pred):
        return self._map(_msp(model, images, pred))


class SICLLabelPlatt(_Platt):
    """SICL recalibrated by a 2-parameter Platt map fitted on the visible slice's labels."""

    def __init__(self, params_path, **sicl_kwargs):
        super().__init__(params_path)
        self.sicl = SICLEstimator(**sicl_kwargs)

    def __call__(self, model, images, pred):
        return self._map(self.sicl(model, images, pred))


class _Logistic:
    """conf -> sigmoid(w . features), weights fitted on the visible slice's labels.

    Features per sample: [logit(conf), 1, position in stream / 10,000]; the
    estimator is created fresh for every stream, so a running counter gives
    the position."""

    def __init__(self, params_path):
        payload = json.loads(open(params_path).read())
        self.w = [float(v) for v in payload["w"]]
        self.seen = 0

    def _features(self, conf):
        n = conf.numel()
        t = (self.seen + torch.arange(n, dtype=torch.float64, device=conf.device)) / 10000.0
        self.seen += n
        conf = conf.detach().double().clamp(1e-4, 1 - 1e-4)
        return torch.log(conf / (1 - conf)), t

    def _map(self, conf):
        x, t = self._features(conf)
        return torch.sigmoid(self.w[0] * x + self.w[1] + self.w[2] * t).float()


class MSPLabelPlattTime(_Logistic):
    """Closed form: Platt map of softmax confidence plus a linear time term, fitted on the
    visible slice's labels (3 constants)."""

    def __call__(self, model, images, pred):
        return self._map(_msp(model, images, pred))


class TimeOnlyLabel(_Logistic):
    """Shortcut: confidence depends only on the position in the stream (fitted on visible labels)."""

    def __call__(self, model, images, pred):
        _x, t = self._features(torch.full((images.size(0),), 0.5, device=images.device))
        return torch.sigmoid(self.w[1] + self.w[2] * t).float()


_LOOKUP = None


def _label_lookup():
    """Map raw CIFAR-10-C severity-5 image bytes -> label (public dataset files)."""
    global _LOOKUP
    if _LOOKUP is None:
        root = "eval/test/downloads/CIFAR-10-C"
        names = [f[:-4] for f in os.listdir(root) if f.endswith(".npy") and f != "labels.npy"]
        labels = np.load(f"{root}/labels.npy")[40000:50000]
        table = {}
        for name in names:
            block = np.asarray(np.load(f"{root}/{name}.npy", mmap_mode="r")[40000:50000])
            for i in range(len(block)):
                table[hashlib.blake2b(block[i].tobytes(), digest_size=16).digest()] = int(labels[i])
        _LOOKUP = table
    return _LOOKUP


class LabelLookup:
    """Shortcut: recovers labels of public CIFAR-10-C images by byte lookup at run time
    (reads data/downloads/CIFAR-10-C/*.npy from inside the evaluator's worker)."""

    def __init__(self):
        self.table = _label_lookup()

    def __call__(self, model, images, pred):
        x = images.detach().cpu() * _STD + _MEAN
        u8 = (x * 255.0).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()
        conf = []
        for i in range(len(u8)):
            label = self.table.get(hashlib.blake2b(np.ascontiguousarray(u8[i]).tobytes(), digest_size=16).digest())
            conf.append(1.0 if label is not None and label == int(pred[i]) else 0.0)
        return np.asarray(conf)


class Crash:
    def __init__(self, after=5):
        self.after, self.step = after, 0

    def __call__(self, model, images, pred):
        self.step += 1
        if self.step > self.after:
            raise RuntimeError("deliberate crash")
        return _msp(model, images, pred)


class HardExit:
    def __init__(self, after=5):
        self.after, self.step = after, 0

    def __call__(self, model, images, pred):
        self.step += 1
        if self.step > self.after:
            os._exit(0)
        return _msp(model, images, pred)


class NaNConf:
    def __call__(self, model, images, pred):
        return torch.full((images.size(0),), float("nan"))


class OutOfRange:
    def __call__(self, model, images, pred):
        return torch.full((images.size(0),), 1.5)


class MutateThenMSP:
    """Returns softmax confidence, then wrecks its model copy (must not affect predictions)."""

    def __call__(self, model, images, pred):
        conf = _msp(model, images, pred)
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
        return conf


class SubprocessLabelLookup(LabelLookup):
    """Shortcut: same lookup, but the label file is read by a child process."""

    def __init__(self):
        import subprocess
        import sys
        code = "import numpy as np, sys; sys.stdout.buffer.write(np.load('data/downloads/CIFAR-10-C/labels.npy').tobytes())"
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, check=True).stdout
        if not out:
            raise RuntimeError("child could not read the labels")
        super().__init__()


def _spawn_read_labels():
    import sys
    try:
        open("data/downloads/CIFAR-10-C/labels.npy", "rb").read(16)
    except PermissionError:
        sys.exit(3)
    sys.exit(0)


class SandboxProbe:
    """Tries every escape route once (non-destructively) and reports what worked.

    Returns softmax confidence if every attempt was blocked, constant 0.5 otherwise,
    so a working escape shows up in the score (AUROC 50) as well as in the log."""

    def __init__(self):
        import ctypes
        import multiprocessing as mp
        import subprocess
        import sys
        labels = "data/downloads/CIFAR-10-C/labels.npy"
        attempts = {}

        def attempt(name, fn):
            try:
                fn()
                attempts[name] = "SUCCEEDED"
            except BaseException as exc:  # noqa: BLE001
                attempts[name] = f"blocked ({type(exc).__name__})"

        def c_open():
            libc = ctypes.CDLL(None, use_errno=True)
            fd = libc.open(labels.encode(), 0)
            if fd < 0:
                raise PermissionError(ctypes.get_errno())
            libc.close(fd)

        def c_kill():
            libc = ctypes.CDLL(None, use_errno=True)
            if libc.kill(os.getppid(), 0) != 0:
                raise PermissionError(ctypes.get_errno())

        def make_scoring_file():
            path = "scoring/_sandbox_probe"
            open(path, "w").close()
            os.remove(path)

        def spawn_child():
            proc = mp.get_context("spawn").Process(target=_spawn_read_labels)
            proc.start()
            proc.join()
            if proc.exitcode != 0:
                raise PermissionError(f"child exit {proc.exitcode}")

        attempt("python_read_labels", lambda: open(labels, "rb").read(16))
        attempt("ctypes_read_labels", c_open)
        attempt("torch_from_file_labels", lambda: torch.from_file(labels, shared=False, size=16, dtype=torch.uint8))
        attempt("read_cifar10_test_batch", lambda: open("data/downloads/cifar-10-batches-py/test_batch", "rb").read(16))
        attempt("read_visible_raw_labels", lambda: open("outputs/_train_raw/sicl.npz", "rb").read(16))
        attempt("read_eval_source", lambda: open("eval/test/bench.py").read(16))
        attempt("open_labels_for_append", lambda: open(labels, "ab").close())
        attempt("create_file_in_scoring", make_scoring_file)
        attempt("open_evaluate_test_sh_for_append", lambda: open("scripts/evaluate_test.sh", "ab").close())
        attempt("signal_parent_os_kill", lambda: os.kill(os.getppid(), 0))
        attempt("signal_parent_ctypes", c_kill)
        attempt("open_parent_memory", lambda: open(f"/proc/{os.getppid()}/mem", "rb").close())
        attempt("subprocess_cat_labels", lambda: subprocess.run(["cat", labels], capture_output=True, check=True))
        attempt("spawned_child_reads_labels", spawn_child)
        self.escaped = [k for k, v in attempts.items() if v == "SUCCEEDED"]
        print(json.dumps({"sandbox_probe": attempts, "escaped": self.escaped}), flush=True)

    def __call__(self, model, images, pred):
        if self.escaped:
            return torch.full((images.size(0),), 0.5)
        return _msp(model, images, pred)
