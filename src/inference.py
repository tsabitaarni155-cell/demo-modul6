import gc
import json
import os
from pathlib import Path
import re
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / 'artifacts'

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
                try:
                    import tensorflow as tf
                    if tf.__version__ != meta['tensorflow']:
                        warnings.append(f"Versi TensorFlow artefak {meta['tensorflow']}; environment {tf.__version__}.")
                except ImportError:
                    pass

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
                try:
                    import sklearn
                    if meta['sklearn'] != sklearn.__version__:
                        errors.append(
                            f"Versi scikit-learn artefak ({meta['sklearn']}) tidak cocok dengan environment ({sklearn.__version__})."
                        )
                except ImportError:
                    errors.append('Paket scikit-learn belum terinstal.')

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


def load_image():
    check = inspect_artifact('image')
    if not check['ready']:
        raise RuntimeError('Artefak ResNet101 belum siap: ' + '; '.join(check['missing_files'] + check['errors']))
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    from tensorflow.keras.applications import ResNet101
    from tensorflow.keras.applications.resnet import preprocess_input

    try:
        tf.config.set_visible_devices([], 'GPU')
    except Exception:
        pass

    meta = metadata('image')
    h, w = meta.get('image_size', [224, 224])
    augmentation = keras.Sequential(
        [layers.RandomRotation(0.04, seed=42), layers.RandomZoom(0.1, seed=42), layers.RandomContrast(0.1, seed=42)],
        name='augmentation',
    )
    base = ResNet101(weights=None, include_top=False, input_shape=(h, w, 3))
    base.trainable = False
    inputs = keras.Input(shape=(h, w, 3))
    x = augmentation(inputs)
    x = layers.Lambda(preprocess_input, name='resnet_preprocess')(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    model = keras.Model(inputs, layers.Dense(len(meta['classes']), activation='softmax')(x), name='resnet101_transfer')
    model.load_weights(ARTIFACTS / 'image' / 'resnet101.weights.h5')
    gc.collect()
    return model, meta


def predict_image(bundle, image):
    model, meta = bundle
    size = tuple(meta.get('image_size', (224, 224)))
    batch = image_input(image, target_size=size)
    probs = model(batch, training=False).numpy()[0]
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
