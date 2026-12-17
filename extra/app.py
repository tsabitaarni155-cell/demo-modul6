import json
import os
from pathlib import Path
from flask import Flask, render_template, request, jsonify
from predict import predict

ROOT = Path(__file__).resolve().parent
STREAMLIT_URL = os.environ.get('STREAMLIT_APP_URL', 'http://localhost:8501').rstrip('/')

app = Flask(__name__, template_folder=str(ROOT / 'templates'), static_folder=str(ROOT / 'static'))
app.config['MAX_CONTENT_LENGTH'] = 16384


@app.get('/')
def index():
    return render_template(
        'index.html',
        metrics=json.loads((ROOT / 'metrics.json').read_text(encoding='utf-8')),
        samples=json.loads((ROOT / 'samples.json').read_text(encoding='utf-8')),
        streamlit_url=STREAMLIT_URL,
    )


@app.post('/predict')
def classify():
    try:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            raise ValueError('JSON tidak valid.')
        return jsonify(predict(payload.get('pixels')))
    except (ValueError, TypeError) as e:
        return jsonify(error=str(e)), 400


if __name__ == '__main__':
    host = os.environ.get('FLASK_HOST', '127.0.0.1')
    port = int(os.environ.get('FLASK_PORT', '5000'))
    app.run(host=host, port=port, debug=False)
