from pathlib import Path
import json, shutil
from google.colab import files
from sklearn.metrics import f1_score
out = Path('/content/deployment_image/artifacts/image'); out.mkdir(parents=True, exist_ok=True)
model.save_weights(out/'resnet101.weights.h5')
(out/'metadata.json').write_text(json.dumps({'classes': list(classes), 'image_size': list(IMG_SIZE), 'tensorflow': tf.__version__, 'accuracy': float(acc), 'macro_f1': float(f1_score(y_true, y_pred, average='macro')), 'test_size': int(len(y_true))}, indent=2))
# The serving architecture is identical; preprocessing is inside the model.
archive_path=shutil.make_archive('/content/artifacts_image','zip','/content/deployment_image')
files.download(archive_path)
