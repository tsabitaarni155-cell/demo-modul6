from pathlib import Path
import ast
import json
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'extra')]

from inference import (
    REQUIRED,
    image_input,
    inspect_artifact,
    is_lfs_pointer,
    normalize_text,
    ready,
    tabular_input,
)
from predict import predict


class ProjectTests(unittest.TestCase):
    def test_image_preprocessing(self):
        a = image_input(Image.new('RGB', (16, 32), (255, 128, 0)))
        self.assertEqual(a.shape, (1, 224, 224, 3))
        self.assertEqual(a.dtype, np.float32)
        np.testing.assert_array_equal(a[0, 0, 0], [255, 128, 0])

    def test_image_grayscale(self):
        self.assertEqual(image_input(Image.new('L', (8, 8))).shape, (1, 224, 224, 3))

    def test_text_normalization(self):
        self.assertEqual(normalize_text('  This\n IS\t not Good.  '), 'this is not good.')

    def test_tabular_transform_not_refit(self):
        frame = pd.DataFrame({'age': [20, 40, 60], 'job': ['a', 'b', 'a']})
        prep = ColumnTransformer(
            [
                ('num', StandardScaler(), ['age']),
                ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['job']),
            ]
        ).fit(frame)
        meta = {'columns': ['age', 'job'], 'numeric': {'age': {}}, 'categorical': {'job': ['a', 'b']}, 'input_dim': 3}
        a = tabular_input({'job': ' b ', 'age': 40}, meta, prep)
        np.testing.assert_allclose(a, [[0, 0, 1]])
        self.assertEqual(a.dtype, np.float32)

    def test_extra_real_predictions(self):
        samples = json.loads((ROOT / 'extra' / 'samples.json').read_text(encoding='utf-8'))
        correct = 0
        for sample in samples:
            r = predict(sample['pixels'])
            self.assertAlmostEqual(sum(r['probabilities'].values()), 1.0)
            self.assertIn(r['prediction'], range(10))
            correct += r['prediction'] == sample['label']
        self.assertGreaterEqual(correct, 8)

    def test_extra_input_validation(self):
        for bad in ([0] * 64, [1] * 63, [99] * 64, [float('nan')] * 64, None):
            with self.subTest(bad=bad):
                with self.assertRaises((ValueError, TypeError)):
                    predict(bad)

    def test_lfs_pointer_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            ptr = Path(tmp) / 'dummy.safetensors'
            ptr.write_bytes(b'version https://git-lfs.github.com/spec/v1\noid sha256:1234\nsize 999\n')
            self.assertTrue(is_lfs_pointer(ptr))
            real = Path(tmp) / 'real.safetensors'
            real.write_bytes(b'\x08\x00\x00\x00\x00\x00\x00\x00{"__metadata__":{}}')
            self.assertFalse(is_lfs_pointer(real))

    def test_artifact_availability(self):
        for key, names in REQUIRED.items():
            info = inspect_artifact(key)
            self.assertEqual(info['kind'], key)
            self.assertEqual(len(info['files']), len(names))
            self.assertTrue(ready(key), f'{key} artifact should be ready: {info}')

    def test_inspect_artifact_invalid_kind(self):
        with self.assertRaises(ValueError):
            inspect_artifact('unknown')

    def test_source_syntax(self):
        for folder in ['src', 'extra']:
            for p in (ROOT / folder).rglob('*.py'):
                ast.parse(p.read_text(encoding='utf-8'))

    def test_image_real_inference(self):
        from inference import load_image, predict_image

        bundle = load_image()
        try:
            for expected in ('rock', 'paper', 'scissors'):
                im = Image.open(ROOT / 'src' / 'assets' / 'samples' / f'{expected}.png')
                probs = predict_image(bundle, im)
                self.assertEqual(set(probs.keys()), {'paper', 'rock', 'scissors'})
                self.assertAlmostEqual(sum(probs.values()), 1.0, places=4)
                top_cls = max(probs.items(), key=lambda x: x[1])[0]
                self.assertEqual(top_cls, expected)
            # Guarantee TensorFlow is isolated in worker process so Linux LLVM never collides with PyTorch
            self.assertNotIn('tensorflow', sys.modules)
        finally:
            close_fn = getattr(bundle[0], 'close', None)
            if callable(close_fn):
                close_fn()

    def test_text_real_inference(self):
        from inference import load_text, predict_text, tokenize_text

        bundle = load_text()
        cases = {
            'positive': 'This product is amazing. The quality is excellent and I am very satisfied with my purchase.',
            'negative': 'The product stopped working after two days. I am very disappointed with the quality.',
            'neutral': 'The package arrived yesterday and contains a keyboard and a USB cable.',
        }
        for expected, review in cases.items():
            probs = predict_text(bundle, review)
            tokens, max_len = tokenize_text(bundle, review)
            self.assertEqual(set(probs.keys()), {'negative', 'neutral', 'positive'})
            self.assertAlmostEqual(sum(probs.values()), 1.0, places=4)
            self.assertEqual(max_len, 128)
            self.assertGreater(len(tokens), 4)
            top_cls = max(probs.items(), key=lambda x: x[1])[0]
            self.assertEqual(top_cls, expected)
        self.assertNotIn('tensorflow', sys.modules)

    def test_tabular_real_inference(self):
        from inference import load_tabular, predict_tabular

        bundle = load_tabular()
        sample = {
            'age': 67, 'workclass': 'Private', 'fnlwgt': 366425, 'education': 'Doctorate',
            'educational-num': 16, 'marital-status': 'Divorced', 'occupation': 'Exec-managerial',
            'relationship': 'Not-in-family', 'capital-gain': 99999, 'capital-loss': 0,
            'hours-per-week': 60, 'native-country': 'United-States',
        }
        out = predict_tabular(bundle, sample)
        self.assertEqual(set(out.keys()), {'Transfer learning', 'From scratch'})
        for probs in out.values():
            self.assertAlmostEqual(sum(probs.values()), 1.0, places=5)
            self.assertEqual(set(probs.keys()), {'<=50K', '>50K'})

    def test_optional_flask_api(self):
        try:
            import flask  # noqa: F401
        except ImportError:
            self.skipTest('Flask belum terinstal')
        import importlib.util

        spec = importlib.util.spec_from_file_location('digits_flask', ROOT / 'extra' / 'app.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sample = json.loads((ROOT / 'extra' / 'samples.json').read_text(encoding='utf-8'))[0]
        client = mod.app.test_client()
        self.assertEqual(client.get('/').status_code, 200)
        self.assertEqual(client.post('/predict', json={'pixels': sample['pixels']}).status_code, 200)
        self.assertEqual(client.post('/predict', json={'pixels': []}).status_code, 400)


if __name__ == '__main__':
    unittest.main()
