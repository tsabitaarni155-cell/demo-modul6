from pathlib import Path
import json, shutil, joblib, sklearn
from google.colab import files
out=Path('/content/deployment_tabular/artifacts/tabular'); out.mkdir(parents=True, exist_ok=True)
joblib.dump(prep, out/'preprocessor.joblib')
clf_tl.save_model(str(out/'tabnet_tl'))
clf_scratch.save_model(str(out/'tabnet_scratch'))
cat_encoder=prep.named_transformers_['cat'].named_steps['encode']
schema={'columns': X_tr.columns.tolist(), 'numeric': {c: {'default': float(X_tr[c].median()) if pd.notna(X_tr[c].median()) else 0., 'min': float(X_tr[c].min()), 'max': float(X_tr[c].max())} for c in num_cols}, 'categorical': {c: [str(v) for v in vals] for c, vals in zip(cat_cols, cat_encoder.categories_)}, 'classes': [0,1], 'sklearn': sklearn.__version__, 'input_dim': int(A_tr.shape[1]), 'metrics': metrics_df.to_dict(orient='records'), 'test_size': int(len(Y_test))}
(out/'metadata.json').write_text(json.dumps(schema,indent=2))
archive_path=shutil.make_archive('/content/artifacts_tabular','zip','/content/deployment_tabular')
files.download(archive_path)
