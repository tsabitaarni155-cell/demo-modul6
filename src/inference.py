import atexit
import base64
import gc
import importlib.metadata as importlib_meta
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import numpy as np
from PIL import Image, ImageOps

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ['USE_TF'] = '0'
os.environ['USE_TORCH'] = '1'
os.environ['TRANSFORMERS_NO_TF'] = '1'

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / 'artifacts'
TF_WORKER_SCRIPT = Path(__file__).resolve().with_name('_tf_worker.py')
IPC_PREFIX = 'MLSTUDIO_IPC:'

REQUIRED = {
    'image': ('metadata.json', 'resnet101.weights.h5'),
    'text': ('metadata.json', 'config.json', 'model.safetensors', 'tokenizer_config.json', 'vocab.txt'),
    'tabular': ('metadata.json', 'preprocessor.joblib', 'tabnet_tl.zip', 'tabnet_scratch.zip'),
}

BINARY_EXTENSIONS = ('.h5', '.keras', '.safetensors', '.pt', '.pth', '.bin', '.joblib', '.zip')
LFS_POINTER_HEADER = b'version https://git-lfs.github.com/spec/v1'

EXPORT_NOTEBOOKS = {
    'image': 'notebooks/export/01_Module5_Export.ipynb',
    'text': 'notebooks/export/02_Module5_Export.ipynb',
    'tabular': 'notebooks/export/03_Module5_Export.ipynb',
}

EXPECTED_META_KEYS = {
    'image': ('classes', 'image_size'),
    'text': ('classes', 'max_length'),
    'tabular': ('columns', 'numeric', 'categorical', 'input_dim', 'sklearn'),
}


def _installed_tf_version() -> str | None:
    """Read TensorFlow package version from dist-info metadata WITHOUT importing TensorFlow C++ libraries."""
    for pkg in ('tensorflow', 'tensorflow-cpu', 'tensorflow-intel'):
        try:
            return importlib_meta.version(pkg)
        except importlib_meta.PackageNotFoundError:
            continue
    return None


def _installed_pkg_version(pkg: str) -> str | None:
    """Read installed package version from dist-info metadata WITHOUT importing heavy ML libraries."""
    try:
        return importlib_meta.version(pkg)
    except importlib_meta.PackageNotFoundError:
        return None


def is_lfs_pointer(path: Path) -> bool:
    """Detect whether a file on disk is an unpulled Git LFS pointer rather than actual binary weights."""
    try:
        with path.open('rb') as fh:
            head = fh.read(64)
        return head.startswith(LFS_POINTER_HEADER)
    except OSError:
        return False


def inspect_artifact(kind):
    """Run automated file, Git LFS pointer, schema, and preprocessing checks before inference."""
    if kind not in REQUIRED:
        raise ValueError(f'Jenis model tidak dikenal: {kind}')
    folder = ARTIFACTS / kind
    files = []
    missing = []
    errors = []
    warnings = []
    meta = None

    for name in REQUIRED[kind]:
        path = folder / name
        if path.is_file():
            size = path.stat().st_size
            files.append((name, True, size))
            if size == 0:
                errors.append(f'File {name} kosong (0 byte).')
            elif name.endswith(BINARY_EXTENSIONS) and is_lfs_pointer(path):
                errors.append(f'File {name} masih berupa Git LFS pointer (objek biner belum terunduh).')
        else:
            files.append((name, False, 0))
            missing.append(name)

    meta_path = folder / 'metadata.json'
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            if not isinstance(meta, dict):
                errors.append('metadata.json harus berupa JSON object.')
                meta = None
        except Exception as exc:
            errors.append(f'metadata.json tidak dapat dibaca: {exc}')

    if meta is not None:
        for req_key in EXPECTED_META_KEYS[kind]:
            if req_key not in meta:
                errors.append(f'Key wajib `{req_key}` tidak ditemukan di metadata.json.')

        if kind == 'image' and 'classes' in meta:
            if not isinstance(meta['classes'], list) or len(meta['classes']) < 2:
                errors.append('metadata.json `classes` tidak valid untuk ResNet101.')
            if 'image_size' in meta and list(meta['image_size']) != [224, 224]:
                warnings.append(f"Ukuran gambar metadata {meta['image_size']} berbeda dari default [224, 224].")
            if 'tensorflow' in meta:
                tf_ver = _installed_tf_version()
                if tf_ver and tf_ver != meta['tensorflow']:
                    warnings.append(f"Versi TensorFlow artefak {meta['tensorflow']}; environment {tf_ver}.")

        elif kind == 'text' and 'classes' in meta:
            if not isinstance(meta['classes'], list) or len(meta['classes']) != 3:
                errors.append('metadata.json `classes` harus memuat 3 kelas sentimen.')
            if 'max_length' in meta and (not isinstance(meta['max_length'], int) or meta['max_length'] <= 0):
                errors.append('metadata.json `max_length` harus bilangan bulat positif.')

        elif kind == 'tabular':
            if 'columns' in meta:
                forbidden = [c for c in ('race', 'gender') if c in meta['columns']]
                if forbidden:
                    errors.append(f'Kolom terlarang ditemukan pada schema tabular: {forbidden}.')
            if 'sklearn' in meta:
                sk_ver = _installed_pkg_version('scikit-learn')
                if sk_ver is None:
                    errors.append('Paket scikit-learn belum terinstal.')
                elif meta['sklearn'] != sk_ver:
                    errors.append(
                        f"Versi scikit-learn artefak ({meta['sklearn']}) tidak cocok dengan environment ({sk_ver})."
                    )

    is_ready = (not missing) and (not errors)
    return {
        'kind': kind,
        'ready': is_ready,
        'files': files,
        'missing_files': missing,
        'errors': errors,
        'warnings': warnings,
        'metadata': meta,
        'export_notebook': EXPORT_NOTEBOOKS[kind],
    }


def ready(kind):
    return inspect_artifact(kind)['ready']


def metadata(kind):
    return json.loads((ARTIFACTS / kind / 'metadata.json').read_text(encoding='utf8'))


def image_input(image, target_size=(224, 224)):
    image = ImageOps.exif_transpose(image).convert('RGB')
    return np.asarray(image.resize(tuple(target_size), Image.Resampling.BILINEAR), dtype=np.float32)[None]


def normalize_text(text):
    return re.sub(r'\s+', ' ', text.lower()).strip()


class _TensorFlowWorkerClient:
    """Persistent subprocess client for ResNet101 inference so TensorFlow never enters the PyTorch process."""

    _is_tf_worker_client = True

    def __init__(self, image_dir: Path):
        self._image_dir = image_dir
        self._lock = threading.Lock()
        self._proc = None
        self._start()
        atexit.register(self.close)

    def _start(self) -> None:
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = '-1'
        env['TF_CPP_MIN_LOG_LEVEL'] = '2'
        env['USE_TF'] = '1'
        env.pop('TRANSFORMERS_NO_TF', None)
        self._proc = subprocess.Popen(
            [sys.executable, '-u', str(TF_WORKER_SCRIPT), str(self._image_dir)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding='utf-8',
            bufsize=1,
            env=env,
        )
        resp = self._read_ipc()
        if not resp.get('ok'):
            err = resp.get('error', 'Gagal memuat worker ResNet101.')
            self.close()
            raise RuntimeError(err)

    def _read_ipc(self) -> dict:
        assert self._proc is not None and self._proc.stdout is not None
        while True:
            line = self._proc.stdout.readline()
            if not line:
                stderr_tail = ''
                if self._proc.stderr is not None:
                    try:
                        stderr_tail = self._proc.stderr.read()[-600:]
                    except Exception:
                        pass
                raise RuntimeError(f'Worker ResNet101 berhenti tak terduga. {stderr_tail}'.strip())
            stripped = line.strip()
            if stripped.startswith(IPC_PREFIX):
                return json.loads(stripped[len(IPC_PREFIX):])

    def predict(self, batch: np.ndarray) -> list[float]:
        contiguous = np.ascontiguousarray(batch, dtype=np.float32)
        payload = {
            'cmd': 'predict',
            'shape': list(contiguous.shape),
            'b64': base64.b64encode(contiguous.tobytes()).decode('ascii'),
        }
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._start()
            assert self._proc is not None and self._proc.stdin is not None
            self._proc.stdin.write(json.dumps(payload) + '\n')
            self._proc.stdin.flush()
            resp = self._read_ipc()
        if not resp.get('ok'):
            raise RuntimeError(resp.get('error', 'Inferensi ResNet101 gagal.'))
        return resp['probs']

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write(json.dumps({'cmd': 'close'}) + '\n')
                proc.stdin.flush()
                proc.wait(timeout=2)
        except Exception:
            pass
        finally:
            if proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=2)
                except Exception:
                    pass
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass


def load_image():
    check = inspect_artifact('image')
    if not check['ready']:
        raise RuntimeError('Artefak ResNet101 belum siap: ' + '; '.join(check['missing_files'] + check['errors']))
    meta = metadata('image')
    worker = _TensorFlowWorkerClient(ARTIFACTS / 'image')
    return worker, meta


def predict_image(bundle, image):
    worker, meta = bundle
    size = tuple(meta.get('image_size', (224, 224)))
    batch = image_input(image, target_size=size)
    if getattr(worker, '_is_tf_worker_client', False) or (
        callable(getattr(worker, 'predict', None)) and not callable(worker)
    ):
        probs = worker.predict(batch)
    else:
        probs = worker(batch, training=False).numpy()[0]
    return {str(cls): float(p) for cls, p in zip(meta['classes'], probs)}


def load_text():
    check = inspect_artifact('text')
    if not check['ready']:
        raise RuntimeError('Artefak BERT belum siap: ' + '; '.join(check['missing_files'] + check['errors']))
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    folder = ARTIFACTS / 'text'
    meta = metadata('text')
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(folder, local_files_only=True)
    if model.config.num_labels != len(meta['classes']):
        raise RuntimeError(f"Jumlah label model ({model.config.num_labels}) tidak sesuai metadata ({len(meta['classes'])}).")
    model.to('cpu')
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    gc.collect()
    return tokenizer, model, meta


def predict_text(bundle, text):
    import torch

    tokenizer, model, meta = bundle
    text = normalize_text(text)
    if not text:
        raise ValueError('Masukkan ulasan yang tidak kosong.')
    inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=meta['max_length'])
    with torch.inference_mode():
        p = torch.softmax(model(**inputs).logits, dim=-1)[0].cpu().numpy()
    return {str(cls): float(val) for cls, val in zip(meta['classes'], p)}


def tokenize_text(bundle, text):
    tokenizer, _, meta = bundle
    cleaned = normalize_text(text)
    if not cleaned:
        return [], int(meta.get('max_length', 128))
    encoded = tokenizer(cleaned, truncation=True, max_length=meta['max_length'], return_tensors=None)
    tokens = tokenizer.convert_ids_to_tokens(encoded['input_ids'])
    return tokens, int(meta.get('max_length', 128))


def load_tabular():
    check = inspect_artifact('tabular')
    if not check['ready']:
        raise RuntimeError('Artefak TabNet belum siap: ' + '; '.join(check['missing_files'] + check['errors']))
    import joblib
    from pytorch_tabnet.tab_model import TabNetClassifier

    meta = metadata('tabular')
    folder = ARTIFACTS / 'tabular'
    prep = joblib.load(folder / 'preprocessor.joblib')
    models = {}
    for name, filename in [('Transfer learning', 'tabnet_tl.zip'), ('From scratch', 'tabnet_scratch.zip')]:
        clf = TabNetClassifier(device_name='cpu', verbose=0)
        clf.load_model(str(folder / filename))
        models[name] = clf
    gc.collect()
    return prep, models, meta


def tabular_input(values, meta, prep):
    import pandas as pd

    row = pd.DataFrame([{c: values.get(c, np.nan) for c in meta['columns']}])
    for c in meta['categorical']:
        row[c] = row[c].map(lambda x: x.strip() if isinstance(x, str) else x)
        row[c] = row[c].replace(r'^\s*(?:\?|)$', np.nan, regex=True)
    for c in meta['numeric']:
        row[c] = pd.to_numeric(row[c], errors='raise')
    a = prep.transform(row).astype(np.float32)
    if a.shape != (1, meta['input_dim']) or not np.isfinite(a).all():
        raise ValueError('Format fitur tidak sesuai training.')
    return a


def predict_tabular(bundle, values):
    prep, models, meta = bundle
    a = tabular_input(values, meta, prep)
    classes = meta.get('classes', [0, 1])
    return {
        name: {
            '<=50K' if int(c) == 0 else '>50K': float(p)
            for c, p in zip(getattr(clf, 'classes_', classes), clf.predict_proba(a)[0])
        }
        for name, clf in models.items()
    }
