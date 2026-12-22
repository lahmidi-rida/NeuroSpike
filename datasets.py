"""Dataset loading and bounded validated custom dataset uploads."""

from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

BUILTINS = [
    {
        "id": "digits",
        "name": "Scikit-learn Digits",
        "description": "1,797 real handwritten 8×8 digit images; offline smoke tests.",
        "shape": "64 features",
        "source": "scikit-learn (bundled)",
    },
    {
        "id": "mnist",
        "name": "MNIST",
        "description": "28×28 handwritten digits; torchvision downloads on first run.",
        "shape": "784 features",
        "source": " torchvision",
    },
    {
        "id": "fashion",
        "name": "Fashion-MNIST",
        "description": "28×28 grayscale clothing images; torchvision downloads on first run.",
        "shape": "784 features",
        "source": "Zalando / torchvision",
    },
    {
        "id": "nmnist",
        "name": "N-MNIST",
        "description": "Neuromorphic event recordings; local raw .bin files or optional Tonic download; polarity count images (not native event-time training).",
        "shape": "2,312 features",
        "source": "Tonic",
    },
]


def list_datasets(root):
    return BUILTINS + [
        {
            "id": f.stem,
            "name": f.stem,
            "description": "Validated user-uploaded NPZ dataset",
            "shape": "User features",
            "source": "Local upload",
        }
        for f in sorted((Path(root) / "datasets").glob("*.npz"))
    ]


def validate_arrays(x, y):
    x = np.asarray(x)
    y = np.asarray(y)
    if x.ndim < 2 or x.shape[0] < 100 or x.shape[0] > 100000 or np.prod(x.shape[1:]) > 4096:
        raise ValueError("X must contain 100–100,000 samples, each with 1–4,096 features.")
    if y.ndim != 1 or len(y) != len(x) or not np.issubdtype(y.dtype, np.integer):
        raise ValueError("y must contain one integer class label per sample.")
    if (
        not np.issubdtype(x.dtype, np.number)
        or np.iscomplexobj(x)
        or not np.isfinite(x).all()
        or x.min() < 0
    ):
        raise ValueError("X must be finite, nonnegative real numeric features.")
    labels, counts = np.unique(y, return_counts=True)
    if not 2 <= len(labels) <= 50 or counts.min() < 5:
        raise ValueError("Require 2–50 classes, with at least 5 samples per class.")
    x = x.astype(np.float32).reshape(len(x), -1)
    if not np.isfinite(x).all():
        raise ValueError("Values exceed float32 scale.")
    # Accept normalized features and 8-bit image data; avoid a learned transformation on test data.
    if x.max() > 255:
        raise ValueError("X must be in [0,1] or [0,255].")
    if x.max() > 1:
        x /= 255.0
    return x, np.searchsorted(labels, y).astype(np.int64)


def upload_npz(path, payload):
    import io, zipfile

    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        if sum(f.file_size for f in z.infolist()) > 100 * 1024**2:
            raise ValueError("Expanded NPZ exceeds 100 MB.")
        if set(z.namelist()) != {"X.npy", "y.npy"}:
            raise ValueError("NPZ must contain exactly X and y arrays.")
    with np.load(io.BytesIO(payload), allow_pickle=False) as f:
        x, y = f["X"], f["y"]
        validate_arrays(x, y)
    np.savez_compressed(path, X=x, y=y)


def _subset(x, y, limit, seed):
    if len(y) <= limit:
        return x, y
    ix, _ = train_test_split(np.arange(len(y)), train_size=limit, stratify=y, random_state=seed)
    return x[ix], y[ix]


def event_histogram(x, y, p):
    x = np.asarray(x, dtype=int)
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=int)
    valid = (x >= 0) & (x < 34) & (y >= 0) & (y < 34) & (p >= 0) & (p < 2)
    frame = np.zeros((34, 34, 2), np.float32)
    np.add.at(frame, (x[valid], y[valid], p[valid]), 1)
    return (frame / max(float(frame.max()), 1)).ravel()


def nmnist_binary(path):
    # Official N-MNIST DAT event records: x, y, polarity + high timestamp bits,
    # timestamp middle and low; overflow records have y=240 and are skipped.
    raw = np.fromfile(path, dtype=np.uint8)
    if len(raw) % 5:
        raise ValueError(f"Invalid N-MNIST event record length: {path.name}")
    events = raw.reshape(-1, 5)
    return event_histogram(events[:, 0], events[:, 1], events[:, 2] >> 7)


def read_local_nmnist(root, train, cap, seed):
    folder = root / "nmnist" / ("Train" if train else "Test")
    if not folder.is_dir():
        return None
    files = sorted(folder.glob("*/*.bin"))
    if not files:
        raise ValueError(f"No class-folder .bin recordings found in {folder}")
    y = np.array([int(f.parent.name) for f in files], dtype=np.int64)
    if len(files) > cap:
        idx, _ = train_test_split(
            np.arange(len(files)), train_size=cap, stratify=y, random_state=seed
        )
    else:
        idx = np.arange(len(files))
    return np.stack([nmnist_binary(files[i]) for i in idx]), y[idx]


def partition_indices(labels, limit, split_seed, validation_fraction):
    """Deterministic stratified training/validation indices, independent of model seed."""
    ids = np.arange(len(labels))
    if len(ids) > limit:
        ids, _ = train_test_split(ids, train_size=limit, stratify=labels, random_state=split_seed)
    fit, val = train_test_split(
        ids,
        test_size=validation_fraction,
        stratify=labels[ids],
        random_state=(split_seed + 1) % (2**32),
    )
    return fit, val


def load_data(
    name, root, limit, split_seed, validation_fraction=0.1, evaluation_split="validation"
):
    """Return train and selected evaluation partition; validation-only jobs never load test data.

    For standard image data the official train partition provides fit/validation.
    Digits and NPZ reserve a stratified 25% test partition first. A fixed split_seed
    is independent of optimizer initialization and encoding RNG.
    """
    import hashlib

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    need_test = evaluation_split == "test"
    xte = yte = None
    if name == "digits":
        d = load_digits()
        x = d.data.astype(np.float32) / 16
        y = d.target.astype(np.int64)
        xtr, xte, ytr, yte = train_test_split(
            x, y, test_size=0.25, stratify=y, random_state=split_seed
        )
    elif name in ("mnist", "fashion"):
        from torchvision.datasets import MNIST, FashionMNIST

        cls = MNIST if name == "mnist" else FashionMNIST
        tr = cls(str(root / "download"), train=True, download=True)
        xtr = tr.data.numpy().reshape(len(tr), -1).astype(np.float32) / 255
        ytr = tr.targets.numpy()
        if need_test:
            te = cls(str(root / "download"), train=False, download=True)
            xte = te.data.numpy().reshape(len(te), -1).astype(np.float32) / 255
            yte = te.targets.numpy()
    elif name == "nmnist":
        local_train = read_local_nmnist(root, True, limit, split_seed)
        if local_train is not None:
            xtr, ytr = local_train
            if need_test:
                local_test = read_local_nmnist(root, False, max(200, limit // 4), split_seed)
                if local_test is None:
                    raise ValueError(
                        "Extract official N-MNIST Test folder before final evaluation."
                    )
                xte, yte = local_test
        else:
            try:
                import tonic
            except ImportError as exc:
                raise ValueError(
                    "Extract official N-MNIST Train and Test folders under data/nmnist, or install optional Tonic support."
                ) from exc
            rng = np.random.default_rng(split_seed)

            def read(train, cap):
                ds = tonic.datasets.NMNIST(save_to=str(root / "download"), train=train)
                ids = rng.choice(len(ds), min(cap, len(ds)), replace=False)
                xx, yy = [], []
                for i in ids:
                    event, label = ds[int(i)]
                    xx.append(event_histogram(event["x"], event["y"], event["p"]))
                    yy.append(label)
                return np.stack(xx), np.asarray(yy, dtype=np.int64)

            xtr, ytr = read(True, limit)
            if need_test:
                xte, yte = read(False, max(200, limit // 4))
    else:
        path = root / "datasets" / f"{name}.npz"
        if not path.is_file():
            raise ValueError("Unknown dataset.")
        with np.load(path, allow_pickle=False) as f:
            x, y = validate_arrays(f["X"], f["y"])
        xtr, xte, ytr, yte = train_test_split(
            x, y, test_size=0.25, stratify=y, random_state=split_seed
        )
    classes = int(ytr.max()) + 1
    fit, val = partition_indices(ytr, limit, split_seed, validation_fraction)
    # Hash the partition indices for auditability; test data is never used to choose hyperparameters.
    split_info = {
        "protocol": "v2_fixed_train_validation_test",
        "split_seed": split_seed,
        "validation_fraction": validation_fraction,
        "fit_samples": len(fit),
        "validation_samples": len(val),
        "evaluation_split": evaluation_split,
        "fit_index_sha256": hashlib.sha256(np.asarray(fit, dtype="<i8").tobytes()).hexdigest(),
        "validation_index_sha256": hashlib.sha256(
            np.asarray(val, dtype="<i8").tobytes()
        ).hexdigest(),
    }
    if need_test:
        # A full standard dataset cap retains every official test example.
        xeval, yeval = _subset(xte, yte, max(200, limit // 4), split_seed)
    else:
        xeval, yeval = xtr[val], ytr[val]
    return xtr[fit], ytr[fit], xeval, yeval, classes, split_info
