from pathlib import Path
import json, shutil
from google.colab import files
out=Path('/content/deployment_text/artifacts/text'); out.mkdir(parents=True, exist_ok=True)
model.eval()
model.save_pretrained(out, safe_serialization=True)
tokenizer.save_pretrained(out)
(out/'metadata.json').write_text(json.dumps({'classes': list(label_names), 'max_length': MAX_LENGTH, 'accuracy': float(test_acc), 'macro_f1': float(report['macro avg']['f1-score']), 'test_size': int(len(y_true))},indent=2))
archive_path=shutil.make_archive('/content/artifacts_text','zip','/content/deployment_text')
files.download(archive_path)
