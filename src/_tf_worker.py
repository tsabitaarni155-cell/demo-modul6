"""Isolated TensorFlow worker process for ResNet101 inference.

Keeping TensorFlow in a dedicated child process prevents the Linux C++ LLVM
command-line option collision (`Option 'bitcode-mdindex-threshold' registered
more than once!`) when PyTorch (BERT / TabNet) runs in the main Streamlit
process, and allows 100% OS memory reclamation when the worker is closed.
"""
import base64
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

PREFIX = 'MLSTUDIO_IPC:'


def _send(payload: dict) -> None:
    sys.__stdout__.write(PREFIX + json.dumps(payload) + '\n')
    sys.__stdout__.flush()


def main() -> None:
    if len(sys.argv) < 2:
        _send({'ok': False, 'error': 'Missing artifacts/image directory path.'})
        return

    image_dir = Path(sys.argv[1])
    try:
        import numpy as np
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers
        from tensorflow.keras.applications import ResNet101
        from tensorflow.keras.applications.resnet import preprocess_input

        try:
            tf.config.set_visible_devices([], 'GPU')
        except Exception:
            pass

        meta = json.loads((image_dir / 'metadata.json').read_text(encoding='utf-8'))
        h, w = meta.get('image_size', [224, 224])

        augmentation = keras.Sequential(
            [
                layers.RandomRotation(0.04, seed=42),
                layers.RandomZoom(0.1, seed=42),
                layers.RandomContrast(0.1, seed=42),
            ],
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
        model = keras.Model(
            inputs,
            layers.Dense(len(meta['classes']), activation='softmax')(x),
            name='resnet101_transfer',
        )
        model.load_weights(image_dir / 'resnet101.weights.h5')
        _send({'ok': True, 'status': 'ready'})
    except Exception as exc:
        _send({'ok': False, 'error': str(exc)})
        return

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
            cmd = msg.get('cmd')
            if cmd == 'close':
                _send({'ok': True})
                break
            if cmd == 'predict':
                shape = tuple(msg['shape'])
                buf = base64.b64decode(msg['b64'])
                arr = np.frombuffer(buf, dtype=np.float32).reshape(shape)
                probs = model(arr, training=False).numpy()[0]
                _send({'ok': True, 'probs': [float(p) for p in probs]})
            else:
                _send({'ok': False, 'error': f'Unknown command: {cmd}'})
        except Exception as exc:
            _send({'ok': False, 'error': str(exc)})


if __name__ == '__main__':
    main()
