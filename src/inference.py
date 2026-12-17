from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / 'artifacts'

REQUIRED = {'image': ('metadata.json','resnet101.weights.h5'), 'text': ('metadata.json','config.json','model.safetensors','tokenizer_config.json'), 'tabular': ('metadata.json','preprocessor.joblib','tabnet_tl.zip','tabnet_scratch.zip')}

def ready(kind):
    return all((ARTIFACTS/kind/name).is_file() for name in REQUIRED[kind])

def metadata(kind):
    return json.loads((ARTIFACTS/kind/'metadata.json').read_text(encoding='utf8'))

def image_input(image):
    image = ImageOps.exif_transpose(image).convert('RGB')
    return np.asarray(image.resize((224,224), Image.Resampling.BILINEAR), dtype=np.float32)[None]

def normalize_text(text):
    return re.sub(r'\s+', ' ', text.lower()).strip()

def load_image():
    from tensorflow import keras
    from tensorflow.keras import layers
    from tensorflow.keras.applications import ResNet101
    from tensorflow.keras.applications.resnet import preprocess_input
    meta = metadata('image')
    augmentation = keras.Sequential([layers.RandomRotation(.04,seed=42), layers.RandomZoom(.1,seed=42), layers.RandomContrast(.1,seed=42)], name='augmentation')
    base = ResNet101(weights=None,include_top=False,input_shape=(224,224,3))
    base.trainable = False
    inputs = keras.Input(shape=(224,224,3))
    x = augmentation(inputs)
    x = layers.Lambda(preprocess_input,name='resnet_preprocess')(x)
    x = base(x,training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128,activation='relu')(x)
    x = layers.Dropout(.3)(x)
    model = keras.Model(inputs,layers.Dense(len(meta['classes']),activation='softmax')(x),name='resnet101_transfer')
    model.load_weights(ARTIFACTS/'image'/'resnet101.weights.h5')
    return model, meta

def predict_image(bundle, image):
    model, meta = bundle
    return dict(zip(meta['classes'],model(image_input(image),training=False).numpy()[0].astype(float)))

def load_text():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    folder = ARTIFACTS/'text'
    tokenizer = AutoTokenizer.from_pretrained(folder,local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(folder,local_files_only=True)
    model.eval()
    return tokenizer, model, metadata('text')

def predict_text(bundle, text):
    import torch
    tokenizer, model, meta = bundle
    text = normalize_text(text)
    if not text: raise ValueError('Masukkan ulasan yang tidak kosong.')
    inputs = tokenizer(text,return_tensors='pt',truncation=True,max_length=meta['max_length'])
    with torch.inference_mode(): p = torch.softmax(model(**inputs).logits,dim=-1)[0].cpu().numpy()
    return dict(zip(meta['classes'],p.astype(float)))

def tokenize_text(bundle, text):
    tokenizer, _, meta = bundle
    cleaned = normalize_text(text)
    if not cleaned: return [], int(meta.get('max_length', 128))
    encoded = tokenizer(cleaned, truncation=True, max_length=meta['max_length'], return_tensors=None)
    tokens = tokenizer.convert_ids_to_tokens(encoded['input_ids'])
    return tokens, int(meta.get('max_length', 128))

def load_tabular():
    import joblib
    from pytorch_tabnet.tab_model import TabNetClassifier
    import sklearn
    meta = metadata('tabular')
    if meta['sklearn'] != sklearn.__version__:
        raise RuntimeError(f"Versi scikit-learn artefak {meta['sklearn']}; environment {sklearn.__version__}. Samakan versinya sebelum load.")
    folder = ARTIFACTS/'tabular'
    prep = joblib.load(folder/'preprocessor.joblib')
    models={}
    for name, filename in [('Transfer learning','tabnet_tl.zip'),('From scratch','tabnet_scratch.zip')]:
        clf=TabNetClassifier(device_name='cpu',verbose=0)
        clf.load_model(str(folder/filename)); models[name]=clf
    return prep,models,meta

def tabular_input(values, meta, prep):
    row = pd.DataFrame([{c:values.get(c,np.nan) for c in meta['columns']}])
    for c in meta['categorical']:
        row[c] = row[c].map(lambda x:x.strip() if isinstance(x,str) else x)
        row[c] = row[c].replace(r'^\s*(?:\?|)$',np.nan,regex=True)
    for c in meta['numeric']: row[c] = pd.to_numeric(row[c],errors='raise')
    a=prep.transform(row).astype(np.float32)
    if a.shape != (1,meta['input_dim']) or not np.isfinite(a).all(): raise ValueError('Format fitur tidak sesuai training.')
    return a

def predict_tabular(bundle, values):
    prep,models,meta=bundle; a=tabular_input(values,meta,prep)
    return {name:{'<=50K' if int(c)==0 else '>50K':float(p) for c,p in zip(clf.classes_,clf.predict_proba(a)[0])} for name,clf in models.items()}
