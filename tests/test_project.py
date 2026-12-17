from pathlib import Path
import sys,json,unittest,ast
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'extra')]
from inference import image_input,normalize_text,tabular_input,ready,REQUIRED,inspect_artifact
from predict import predict
class ProjectTests(unittest.TestCase):
    def test_image_preprocessing(self):
        a=image_input(Image.new('RGB',(16,32),(255,128,0)))
        self.assertEqual(a.shape,(1,224,224,3));self.assertEqual(a.dtype,np.float32)
        np.testing.assert_array_equal(a[0,0,0],[255,128,0])
    def test_image_grayscale(self): self.assertEqual(image_input(Image.new('L',(8,8))).shape,(1,224,224,3))
    def test_text_normalization(self): self.assertEqual(normalize_text('  This\n IS\t not Good.  '),'this is not good.')
    def test_tabular_transform_not_refit(self):
        frame=pd.DataFrame({'age':[20,40,60],'job':['a','b','a']}); prep=ColumnTransformer([('num',StandardScaler(),['age']),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['job'])]).fit(frame)
        meta={'columns':['age','job'],'numeric':{'age':{}},'categorical':{'job':['a','b']},'input_dim':3}
        a=tabular_input({'job':' b ','age':40},meta,prep)
        np.testing.assert_allclose(a,[[0,0,1]]); self.assertEqual(a.dtype,np.float32)
    def test_extra_real_predictions(self):
        samples=json.loads((ROOT/'extra'/'samples.json').read_text());correct=0
        for sample in samples:
            r=predict(sample['pixels']);self.assertAlmostEqual(sum(r['probabilities'].values()),1);self.assertIn(r['prediction'],range(10));correct+=r['prediction']==sample['label']
        self.assertGreaterEqual(correct,8)
    def test_extra_input_validation(self):
        for bad in ([0]*64,[1]*63,[99]*64,[float('nan')]*64,None):
            with self.subTest(bad=bad):
                with self.assertRaises((ValueError,TypeError)):predict(bad)
    def test_artifact_availability(self):
        for key, names in REQUIRED.items():
            info=inspect_artifact(key)
            self.assertEqual(info['kind'],key)
            self.assertEqual(len(info['files']),len(names))
            if not all((ROOT/'artifacts'/key/name).is_file() for name in names):
                self.assertFalse(ready(key))
                self.assertTrue(len(info['missing_files'])>0)
    def test_inspect_artifact_invalid_kind(self):
        with self.assertRaises(ValueError):inspect_artifact('unknown')
    def test_source_syntax(self):
        for folder in ['src','extra']:
            for p in (ROOT/folder).glob('*.py'):ast.parse(p.read_text())
    def test_optional_flask_api(self):
        try:import flask
        except ImportError:self.skipTest('Flask belum terinstal')
        import importlib.util
        spec=importlib.util.spec_from_file_location('digits_flask',ROOT/'extra'/'app.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        sample=json.loads((ROOT/'extra'/'samples.json').read_text())[0]; client=mod.app.test_client()
        self.assertEqual(client.get('/').status_code,200);self.assertEqual(client.post('/predict',json={'pixels':sample['pixels']}).status_code,200);self.assertEqual(client.post('/predict',json={'pixels':[]}).status_code,400)
if __name__=='__main__':unittest.main()
