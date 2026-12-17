import base64
import gc
import hashlib
import html
import io
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from time import perf_counter

import streamlit as st
from PIL import Image

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from inference import (
    ROOT,
    inspect_artifact,
    load_image,
    load_tabular,
    load_text,
    metadata,
    predict_image,
    predict_tabular,
    predict_text,
    ready,
    tokenize_text,
)
from components.charts import confusion_matrix_html, training_curves_html
from components.evaluation import render_evaluation_section
from components.hero import render_hero
from components.model_directory import render_model_directory
from components.navigation import render_floating_navigation, render_footer
from components.prediction_result import (
    render_empty_state,
    render_prediction_panel,
    render_token_chips,
)

st.set_page_config(
    page_title='ML Studio — Interactive Model Workspace',
    layout='wide',
    initial_sidebar_state='collapsed',
)

ASSETS = SRC_DIR / 'assets'
SAMPLES_DIR = ASSETS / 'samples'
FLASK_URL = os.environ.get('FLASK_APP_URL', 'http://127.0.0.1:5000').rstrip('/')


def _combined_css() -> str:
    parts = [
        (ASSETS / 'style.css').read_text(encoding='utf-8'),
        (ASSETS / 'animations.css').read_text(encoding='utf-8'),
        (ASSETS / 'responsive.css').read_text(encoding='utf-8'),
    ]
    return '\n'.join(parts)


st.markdown(f'<style>{_combined_css()}</style>', unsafe_allow_html=True)

EXTRA_METRICS = json.loads((ROOT / 'extra' / 'metrics.json').read_text(encoding='utf-8'))
EXTRA_SAMPLES = json.loads((ROOT / 'extra' / 'samples.json').read_text(encoding='utf-8'))

# Historical Module 5 evaluation records (never altered or mixed with live inference)
MODEL_EVAL = {
    'ResNet101': {
        'task': 'Image Classification',
        'dataset': 'citra.zip (3 classes)',
        'accuracy': 1.0000,
        'precision': 1.0000,
        'recall': 1.0000,
        'f1': 1.0000,
        'test_n': 378,
        'cm_path': ROOT / 'evidence' / '01_18_02.png',
        'curve_path': ROOT / 'evidence' / '01_18_00.png',
        'note': 'Transfer learning ResNet101 pada tiga kelas gesture tangan (rock, paper, scissors).',
        'arch_summary': 'Input 224×224 RGB → ResNet101 frozen backbone → GlobalAveragePooling2D → Dense(128, ReLU) → Dropout(0.3) → Softmax(3).',
    },
    'BERT': {
        'task': 'Text Classification',
        'dataset': 'teks.csv (3 classes)',
        'accuracy': 0.865649,
        'precision': 0.803779,
        'recall': 0.816451,
        'f1': 0.808516,
        'test_n': 1965,
        'cm_path': ROOT / 'evidence' / '02_14_04.png',
        'curve_path': ROOT / 'evidence' / '02_14_00.png',
        'note': 'Fine-tuned bert-base-uncased selama 3 epoch untuk sentimen ulasan produk berbahasa Inggris.',
        'arch_summary': 'WordPiece tokenizer (max 128 tokens) → 12-layer BERT encoder → Sequence classification head (negative, neutral, positive).',
    },
    'TabNet TL': {
        'task': 'Tabular Classification',
        'dataset': 'tabular.csv (2 classes)',
        'accuracy': 0.821743,
        'precision': 0.763093,
        'recall': 0.818249,
        'f1': 0.780529,
        'weighted_f1': 0.830119,
        'test_n': 6586,
        'cm_path': ROOT / 'evidence' / '03_16_04.png',
        'curve_path': ROOT / 'evidence' / '03_16_01.png',
        'note': 'TabNet dengan unsupervised pretraining (mask ratio 0.5) dilanjutkan supervised fine-tuning.',
        'arch_summary': '98 preprocessed features (race & gender excluded) → TabNet encoder (n_d=16, n_a=16, n_steps=3, entmax).',
    },
    'TabNet Scratch': {
        'task': 'Tabular Classification',
        'dataset': 'tabular.csv (2 classes)',
        'accuracy': 0.811570,
        'precision': 0.753966,
        'recall': 0.812650,
        'f1': 0.770825,
        'weighted_f1': 0.821210,
        'test_n': 6586,
        'cm_path': ROOT / 'evidence' / '03_16_07.png',
        'curve_path': ROOT / 'evidence' / '03_16_01.png',
        'note': 'Baseline TabNet dengan arsitektur identik yang dilatih langsung dari awal tanpa pretraining.',
        'arch_summary': '98 preprocessed features → TabNetClassifier baseline pada split test yang sama (6,586 baris).',
    },
    'Digits (Extra)': {
        'task': 'Extra Experiment',
        'dataset': 'sklearn Digits (10 classes)',
        'accuracy': EXTRA_METRICS['accuracy'],
        'precision': EXTRA_METRICS['report']['macro avg']['precision'],
        'recall': EXTRA_METRICS['report']['macro avg']['recall'],
        'f1': EXTRA_METRICS['macro_f1'],
        'test_n': EXTRA_METRICS['test_size'],
        'cm_path': ROOT / 'extra' / 'confusion.png',
        'curve_path': None,
        'note': 'Pipeline StandardScaler + Logistic Regression pada citra angka tulisan tangan 8 × 8.',
        'arch_summary': '64 fitur intensitas piksel (0–16) → StandardScaler → LogisticRegression (max_iter=2000).',
    },
}

IMAGE_SAMPLES = [
    ('Rock', SAMPLES_DIR / 'rock.png'),
    ('Paper', SAMPLES_DIR / 'paper.png'),
    ('Scissors', SAMPLES_DIR / 'scissors.png'),
]

TEXT_SAMPLES = {
    'Positive': 'This keyboard feels great, the keys are responsive, and it works perfectly out of the box.',
    'Neutral': 'It arrived on time and looks as described, though the cord is slightly longer than expected.',
    'Negative': 'The mouse stopped working after two days and the scroll wheel became completely unresponsive.',
}

TABULAR_LABELS = {
    'age': 'Age',
    'education': 'Education',
    'educational-num': 'Education years',
    'marital-status': 'Marital status',
    'relationship': 'Household role',
    'native-country': 'Country',
    'workclass': 'Work sector',
    'occupation': 'Occupation',
    'hours-per-week': 'Weekly working hours',
    'capital-gain': 'Capital gain',
    'capital-loss': 'Capital loss',
    'fnlwgt': 'Census sample weight',
}

TABULAR_GROUPS = [
    ('01', 'Personal & Education', ['age', 'education', 'educational-num', 'marital-status', 'relationship', 'native-country']),
    ('02', 'Employment', ['workclass', 'occupation', 'hours-per-week']),
    ('03', 'Financial Information', ['capital-gain', 'capital-loss', 'fnlwgt']),
]

TABULAR_PRESETS = {
    'Default profile (Median / Mode)': {
        'age': 37, 'workclass': 'Private', 'fnlwgt': 178100, 'education': 'Some-college',
        'educational-num': 10, 'marital-status': 'Married-civ-spouse', 'occupation': 'Prof-specialty',
        'relationship': 'Husband', 'capital-gain': 0, 'capital-loss': 0,
        'hours-per-week': 40, 'native-country': 'United-States',
    },
    'Sample A — Doctorate, Executive, 60 hrs/wk': {
        'age': 67, 'workclass': 'Private', 'fnlwgt': 366425, 'education': 'Doctorate',
        'educational-num': 16, 'marital-status': 'Divorced', 'occupation': 'Exec-managerial',
        'relationship': 'Not-in-family', 'capital-gain': 99999, 'capital-loss': 0,
        'hours-per-week': 60, 'native-country': 'United-States',
    },
    'Sample B — Bachelors, Executive, 40 hrs/wk': {
        'age': 31, 'workclass': 'Private', 'fnlwgt': 174201, 'education': 'Bachelors',
        'educational-num': 13, 'marital-status': 'Married-civ-spouse', 'occupation': 'Exec-managerial',
        'relationship': 'Husband', 'capital-gain': 0, 'capital-loss': 0,
        'hours-per-week': 40, 'native-country': 'United-States',
    },
    'Sample C — Some-college, Service, 40 hrs/wk': {
        'age': 25, 'workclass': 'State-gov', 'fnlwgt': 149248, 'education': 'Some-college',
        'educational-num': 10, 'marital-status': 'Never-married', 'occupation': 'Other-service',
        'relationship': 'Not-in-family', 'capital-gain': 0, 'capital-loss': 0,
        'hours-per-week': 40, 'native-country': 'United-States',
    },
}


def _release_heavy_bundle(bundle) -> None:
    try:
        if isinstance(bundle, tuple) and len(bundle) >= 1:
            close_fn = getattr(bundle[0], 'close', None)
            if callable(close_fn):
                close_fn()
    except Exception:
        pass
    gc.collect()


@st.cache_resource(max_entries=1, on_release=_release_heavy_bundle, show_spinner=False)
def _heavy_model_bundle(kind: str):
    gc.collect()
    if kind == 'image':
        return load_image()
    if kind == 'text':
        return load_text()
    raise ValueError(f'Unknown heavy bundle kind: {kind}')


def image_bundle():
    return _heavy_model_bundle('image')


def text_bundle():
    return _heavy_model_bundle('text')


@st.cache_resource(max_entries=1, show_spinner=False)
def tab_bundle():
    return load_tabular()


@st.cache_data
def data_uri(path_str: str, mime: str = 'image/png') -> str:
    return f'data:{mime};base64,' + base64.b64encode(Path(path_str).read_bytes()).decode()


def status_pill_html(is_ready: bool, ready_label: str = 'Ready', pending_label: str = 'Model belum tersedia') -> str:
    cls = 'ready' if is_ready else 'pending'
    label = ready_label if is_ready else pending_label
    return f'<span class="studio-status {cls}"><span class="s-dot"></span>{html.escape(label)}</span>'


def render_page_header(index_tag: str, title: str, subtitle: str, is_ready: bool, ready_text: str = 'Ready') -> None:
    st.markdown(
        f'<header class="ws-page-header">'
        f'<div>'
        f'<span class="section-index-tag">{html.escape(index_tag)}</span>'
        f'<h1>{html.escape(title)}</h1>'
        f'<p>{html.escape(subtitle)}</p>'
        f'</div>'
        f'<div>{status_pill_html(is_ready, ready_label=ready_text)}</div>'
        f'</header>',
        unsafe_allow_html=True,
    )


def run_inference(state_key: str, fingerprint: str, trigger: bool, fn):
    state = st.session_state.get(state_key)
    if trigger:
        st.session_state.pop(state_key, None)
        try:
            with st.spinner('Running model inference...'):
                t0 = perf_counter()
                output = fn()
                elapsed = perf_counter() - t0
            state = (fingerprint, output, elapsed)
            st.session_state[state_key] = state
        except Exception as err:
            st.error(f'Inferensi gagal: {err}')
            return None
    return state if state and state[0] == fingerprint else None


def render_model_details_expander(kind: str, eval_key: str) -> None:
    info = inspect_artifact(kind)
    rec = MODEL_EVAL[eval_key]
    with st.expander('Model evaluation & technical details'):
        st.markdown(
            f'<div class="eval-kpi-grid">'
            f'<div class="eval-kpi"><small>Accuracy</small><strong>{rec["accuracy"]:.2%}</strong></div>'
            f'<div class="eval-kpi"><small>Precision</small><strong>{rec["precision"]:.4f}</strong></div>'
            f'<div class="eval-kpi"><small>Recall</small><strong>{rec["recall"]:.4f}</strong></div>'
            f'<div class="eval-kpi"><small>Macro F1</small><strong>{rec["f1"]:.4f}</strong></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns([1.05, 1.15], gap='large')
        with c1:
            st.markdown(confusion_matrix_html(eval_key), unsafe_allow_html=True)
        with c2:
            curves = training_curves_html(eval_key)
            if curves:
                st.markdown(curves, unsafe_allow_html=True)
            st.caption(f"Architecture: {rec['arch_summary']}")
        if not info['ready']:
            missing = ', '.join(info['missing_files']) if info['missing_files'] else '; '.join(info['errors'])
            st.caption(f"Checkpoint status: belum diekspor ({missing}). Gunakan `{info['export_notebook']}` di Google Colab untuk mengekspor artefak.")


def check_flask_online(url: str) -> bool:
    try:
        req = urllib.request.Request(f'{url}/', method='GET')
        with urllib.request.urlopen(req, timeout=0.45) as resp:
            return resp.status == 200
    except Exception:
        return False


def call_flask_predict(url: str, pixels: list[float]) -> dict:
    body = json.dumps({'pixels': pixels}).encode('utf-8')
    req = urllib.request.Request(
        f'{url}/predict',
        data=body,
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    try:
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            return json.loads(resp.read().decode('utf-8'))
    except urllib.error.HTTPError as err:
        payload = json.loads(err.read().decode('utf-8'))
        raise ValueError(payload.get('error', 'Input ditolak server Flask.')) from err


# ---------------------------------------------------------------------------
# App State & Floating Navigation
# ---------------------------------------------------------------------------
if 'nav_page' not in st.session_state:
    st.session_state['nav_page'] = 'Overview'

active_page = st.session_state['nav_page']
ready_map = {k: ready(k) for k in ('image', 'text', 'tabular')}
extra_joblib_ready = (ROOT / 'extra' / 'digits_model.joblib').is_file()

render_floating_navigation(active_page)
st.markdown('<div class="page-enter">', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# PAGE 00 — OVERVIEW
# ---------------------------------------------------------------------------
if active_page == 'Overview':
    paper_uri = (
        data_uri(str(SAMPLES_DIR / 'paper.png'), 'image/png')
        if (SAMPLES_DIR / 'paper.png').is_file()
        else data_uri(str(ASSETS / 'gestures.webp'), 'image/webp')
    )
    render_hero()
    render_model_directory(ready_map, extra_joblib_ready, paper_uri)
    render_evaluation_section(MODEL_EVAL, ROOT)


# ---------------------------------------------------------------------------
# PAGE 01 — IMAGE CLASSIFICATION (ResNet101)
# ---------------------------------------------------------------------------
elif active_page == 'Image':
    info_img = inspect_artifact('image')
    available = info_img['ready']

    render_page_header(
        '01 / IMAGE CLASSIFICATION',
        'Classify an image.',
        'Upload a hand gesture or choose a sample.',
        available,
    )

    if 'img_ver' not in st.session_state:
        st.session_state['img_ver'] = 0
    if 'selected_img_sample' not in st.session_state:
        st.session_state['selected_img_sample'] = None

    def pick_img_sample(name: str) -> None:
        st.session_state['selected_img_sample'] = name
        st.session_state.pop('image_result', None)

    def reset_image_workspace() -> None:
        st.session_state['img_ver'] += 1
        st.session_state['selected_img_sample'] = None
        st.session_state.pop('image_result', None)

    col_left, col_right = st.columns([1.2, 1], gap='large')

    with col_left:
        with st.container(border=True):
            uploaded = st.file_uploader(
                'Upload hand gesture image (PNG, JPG, WEBP)',
                type=['png', 'jpg', 'jpeg', 'webp'],
                key=f'img_uploader_{st.session_state["img_ver"]}',
            )

            st.markdown(
                '<div style="font-family:var(--font-mono);font-size:11.5px;color:var(--text-secondary);margin:14px 0 8px">'
                'OR CHOOSE A DATASET SAMPLE</div>',
                unsafe_allow_html=True,
            )
            with st.container(key='img_sample_strip'):
                s_cols = st.columns(3, gap='small')
                active_sample = st.session_state['selected_img_sample'] if uploaded is None else None
                for col_s, (s_name, s_path) in zip(s_cols, IMAGE_SAMPLES):
                    with col_s:
                        if s_path.is_file():
                            uri = data_uri(str(s_path), 'image/png')
                            sel_cls = 'selected' if active_sample == s_name else ''
                            st.markdown(
                                f'<div class="sample-thumb-card {sel_cls}">'
                                f'<img src="{uri}" alt="{html.escape(s_name)} sample">'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
                            st.button(
                                s_name,
                                key=f'use_sample_{s_name}',
                                type='primary' if active_sample == s_name else 'secondary',
                                on_click=pick_img_sample,
                                args=(s_name,),
                                width='stretch',
                            )

            img = None
            fingerprint = None
            preview_uri = None
            meta_line = ''

            if uploaded is not None:
                try:
                    raw = uploaded.getvalue()
                    img = Image.open(io.BytesIO(raw))
                    img.load()
                    fingerprint = hashlib.sha256(raw).hexdigest()
                    mime = uploaded.type or 'image/png'
                    preview_uri = f'data:{mime};base64,' + base64.b64encode(raw).decode()
                    meta_line = f'{img.width} × {img.height} px · {img.mode} · {len(raw) / 1024:.1f} KB'
                except Exception:
                    st.error('File gambar tidak valid atau rusak.')
                    img = None
            elif active_sample:
                sample_map = dict(IMAGE_SAMPLES)
                s_path = sample_map.get(active_sample)
                if s_path and s_path.is_file():
                    raw = s_path.read_bytes()
                    img = Image.open(io.BytesIO(raw))
                    img.load()
                    fingerprint = hashlib.sha256(raw).hexdigest()
                    preview_uri = data_uri(str(s_path), 'image/png')
                    meta_line = f'Sample: {active_sample} · {img.width} × {img.height} px · RGB'

            if img is not None and preview_uri is not None:
                scan_cls = 'scanning' if available else ''
                st.markdown(
                    f'<div class="image-preview-stage {scan_cls}">'
                    f'<img src="{preview_uri}" alt="Selected hand gesture preview">'
                    f'</div>'
                    f'<div class="meta-caption-row"><span>{html.escape(meta_line)}</span></div>',
                    unsafe_allow_html=True,
                )

            b_pred, b_rst = st.columns([1.6, 1], gap='small')
            with b_pred:
                do_predict = st.button(
                    'Predict',
                    key='img_predict_btn',
                    type='primary',
                    disabled=(not available or img is None),
                    width='stretch',
                )
            with b_rst:
                st.button(
                    'Reset',
                    key='img_reset_btn',
                    type='secondary',
                    on_click=reset_image_workspace,
                    width='stretch',
                )

    with col_right:
        with st.container(border=True):
            res = (
                run_inference('image_result', fingerprint, do_predict, lambda: predict_image(image_bundle(), img))
                if (available and img is not None)
                else None
            )
            if res is not None:
                render_prediction_panel(res[1], res[2], dl_key='resnet101_prediction')
            else:
                sub_msg = (
                    'Select a sample or upload a gesture image, then run prediction.'
                    if available
                    else 'Preview gambar dan sampel tetap dapat digunakan. Ekspor checkpoint ResNet101 untuk mengaktifkan tombol Predict.'
                )
                render_empty_state('image_scan', 'Awaiting image prediction', sub_msg)

    st.write('')
    render_model_details_expander('image', 'ResNet101')


# ---------------------------------------------------------------------------
# PAGE 02 — TEXT CLASSIFICATION (BERT)
# ---------------------------------------------------------------------------
elif active_page == 'Text':
    info_txt = inspect_artifact('text')
    available = info_txt['ready']

    render_page_header(
        '02 / TEXT CLASSIFICATION',
        'Analyze sentiment.',
        'Enter an English product review.',
        available,
    )

    if 'txt_body' not in st.session_state:
        st.session_state['txt_body'] = ''

    def load_text_sample(kind_label: str) -> None:
        st.session_state['txt_body'] = TEXT_SAMPLES[kind_label]
        st.session_state.pop('text_result', None)

    def clear_text_workspace() -> None:
        st.session_state['txt_body'] = ''
        st.session_state.pop('text_result', None)

    col_left, col_right = st.columns([1, 1], gap='large')

    with col_left:
        with st.container(border=True):
            st.markdown(
                '<div style="font-family:var(--font-mono);font-size:11.5px;color:var(--text-secondary);margin-bottom:8px">'
                'SAMPLE REVIEWS</div>',
                unsafe_allow_html=True,
            )
            sc1, sc2, sc3 = st.columns(3, gap='small')
            for col_b, label_k in zip((sc1, sc2, sc3), ('Positive', 'Neutral', 'Negative')):
                with col_b:
                    is_cur = st.session_state.get('txt_body') == TEXT_SAMPLES[label_k]
                    st.button(
                        label_k,
                        key=f'sample_txt_{label_k}',
                        type='primary' if is_cur else 'secondary',
                        on_click=load_text_sample,
                        args=(label_k,),
                        width='stretch',
                    )

            st.write('')
            user_text = st.text_area(
                'English product review',
                key='txt_body',
                height=200,
                max_chars=5000,
                placeholder='Type or paste an English product review...',
            )
            chars = len(user_text)
            words = len(user_text.split()) if user_text.strip() else 0
            st.markdown(
                f'<div class="meta-caption-row">'
                f'<span>{chars} / 5,000 characters</span>'
                f'<span>{words} words</span>'
                f'<span>Max 128 WordPiece tokens</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

            b_run, b_clr = st.columns([1.6, 1], gap='small')
            with b_run:
                do_analyze = st.button(
                    'Analyze Sentiment',
                    key='txt_predict_btn',
                    type='primary',
                    disabled=(not available or not user_text.strip()),
                    width='stretch',
                )
            with b_clr:
                st.button(
                    'Clear',
                    key='txt_clear_btn',
                    type='secondary',
                    on_click=clear_text_workspace,
                    width='stretch',
                )

    with col_right:
        with st.container(border=True):
            def _run_bert_analysis():
                bundle = text_bundle()
                probs = predict_text(bundle, user_text)
                tokens, max_len = tokenize_text(bundle, user_text)
                return probs, tokens, max_len

            res = (
                run_inference('text_result', user_text, do_analyze, _run_bert_analysis)
                if (available and user_text.strip())
                else None
            )
            if res is not None:
                payload, elapsed = res[1], res[2]
                if isinstance(payload, tuple) and len(payload) == 3:
                    probs, tokens, max_len = payload
                else:
                    probs, tokens, max_len = payload, [], 128
                render_prediction_panel(probs, elapsed, dl_key='bert_sentiment', sentiment_mode=True)
                if tokens:
                    render_token_chips(tokens, max_len)
            else:
                sub_msg = (
                    'Choose a sample review or write your own, then click Analyze Sentiment.'
                    if available
                    else 'Editor teks dan contoh ulasan siap dicoba. Ekspor checkpoint fine-tuned BERT untuk menjalankan analisis dan tokenisasi asli.'
                )
                render_empty_state('text_tokens', 'Awaiting review text', sub_msg)

    st.write('')
    render_model_details_expander('text', 'BERT')


# ---------------------------------------------------------------------------
# PAGE 03 — TABULAR CLASSIFICATION (TabNet TL vs From Scratch)
# ---------------------------------------------------------------------------
elif active_page == 'Tabular':
    info_tab = inspect_artifact('tabular')
    available = info_tab['ready']

    render_page_header(
        '03 / TABULAR CLASSIFICATION',
        'Compare two models.',
        'Test the same input with two TabNet approaches.',
        available,
    )

    if 'tab_ver' not in st.session_state:
        st.session_state['tab_ver'] = 0

    def reset_tabular_workspace() -> None:
        st.session_state['tab_ver'] += 1
        st.session_state.pop('tabular_result', None)

    if available:
        meta = metadata('tabular')
        ctrl_l, ctrl_r = st.columns([3.5, 1], vertical_alignment='bottom')
        with ctrl_l:
            preset_key = st.selectbox(
                'Sample profile',
                list(TABULAR_PRESETS.keys()),
                key=f'tab_preset_{st.session_state["tab_ver"]}',
            )
        with ctrl_r:
            st.button('Reset', key='tab_top_reset', type='secondary', on_click=reset_tabular_workspace, width='stretch')

        preset = TABULAR_PRESETS[preset_key]
        all_cols = list(meta['columns'])
        assigned = set()
        grouped = []
        for g_num, g_title, g_cols in TABULAR_GROUPS:
            present = [c for c in g_cols if c in all_cols]
            if present:
                grouped.append((g_num, g_title, present))
                assigned.update(present)
        extra_cols = [c for c in all_cols if c not in assigned]
        if extra_cols:
            grouped.append(('04', 'Additional Features', extra_cols))

        vals = {}
        with st.form(f'studio_tab_form_{st.session_state["tab_ver"]}'):
            for g_idx, (g_num, g_title, g_cols) in enumerate(grouped):
                first_cls = ' first' if g_idx == 0 else ''
                st.markdown(
                    f'<div class="tab-group-head{first_cls}"><span>{html.escape(g_num)}</span>'
                    f'<strong>{html.escape(g_title)}</strong></div>',
                    unsafe_allow_html=True,
                )
                cols = st.columns(3, gap='medium')
                for idx, col_name in enumerate(g_cols):
                    friendly = TABULAR_LABELS.get(col_name, col_name)
                    with cols[idx % 3]:
                        if col_name in meta['numeric']:
                            n_info = meta['numeric'][col_name]
                            raw_def = float(preset.get(col_name, n_info['default']))
                            clamped = max(float(n_info['min']), min(float(n_info['max']), raw_def))
                            is_int_like = all(float(n_info[k]).is_integer() for k in ('min', 'max', 'default'))
                            if is_int_like:
                                vals[col_name] = st.number_input(
                                    friendly,
                                    min_value=int(n_info['min']),
                                    max_value=int(n_info['max']),
                                    value=int(round(clamped)),
                                    step=1,
                                )
                            else:
                                vals[col_name] = st.number_input(
                                    friendly,
                                    min_value=float(n_info['min']),
                                    max_value=float(n_info['max']),
                                    value=clamped,
                                )
                        else:
                            opts = meta['categorical'][col_name]
                            opt_idx = opts.index(preset[col_name]) if col_name in preset and preset[col_name] in opts else 0
                            vals[col_name] = st.selectbox(friendly, opts, index=opt_idx)

            st.write('')
            do_tab = st.form_submit_button('Run prediction', type='primary', width='stretch')

        fingerprint = json.dumps(vals, sort_keys=True)
        res = run_inference('tabular_result', fingerprint, do_tab, lambda: predict_tabular(tab_bundle(), vals))

        st.write('')
        if res is not None:
            outputs, elapsed = res[1], res[2]
            tl_probs = outputs.get('Transfer learning', {})
            sc_probs = outputs.get('From scratch', {})
            tl_top = max(tl_probs.items(), key=lambda x: x[1])[0] if tl_probs else ''
            sc_top = max(sc_probs.items(), key=lambda x: x[1])[0] if sc_probs else ''
            same = tl_top == sc_top

            dot_color = '#168655' if same else '#A15C00'
            summary_txt = (
                f'Both models predict the same class ({tl_top})'
                if same
                else f'Models predict different classes: Transfer Learning ({tl_top}) vs From Scratch ({sc_top})'
            )
            st.markdown(
                f'<div class="agreement-pill">'
                f'<span style="width:8px;height:8px;border-radius:50%;background:{dot_color};display:inline-block"></span>'
                f'<span>{html.escape(summary_txt)} &nbsp;&middot;&nbsp; Combined latency {elapsed * 1000:.1f} ms</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

            col_tl, col_sc = st.columns(2, gap='large')
            with col_tl:
                with st.container(border=True):
                    st.markdown(
                        '<div style="font-family:var(--font-mono);font-size:11.5px;color:var(--primary);margin-bottom:4px">'
                        'PRETRAINED + FINE-TUNED</div>'
                        '<h3 style="font-size:22px;margin-bottom:14px">TabNet Transfer Learning</h3>',
                        unsafe_allow_html=True,
                    )
                    render_prediction_panel(
                        tl_probs,
                        None,
                        dl_key='tabnet_transfer_learning',
                        tone='blue',
                        fixed_class_order=['<=50K', '>50K'],
                    )
            with col_sc:
                with st.container(border=True):
                    st.markdown(
                        '<div style="font-family:var(--font-mono);font-size:11.5px;color:var(--text-secondary);margin-bottom:4px">'
                        'SUPERVISED BASELINE</div>'
                        '<h3 style="font-size:22px;margin-bottom:14px">TabNet From Scratch</h3>',
                        unsafe_allow_html=True,
                    )
                    render_prediction_panel(
                        sc_probs,
                        None,
                        dl_key='tabnet_from_scratch',
                        tone='charcoal',
                        fixed_class_order=['<=50K', '>50K'],
                    )
            st.caption('Confidence menunjukkan probabilitas internal masing-masing model pada satu sampel, bukan ukuran akurasi umum.')
        else:
            c1, c2 = st.columns(2, gap='large')
            with c1:
                render_empty_state('tabular_grid', 'TabNet Transfer Learning', 'Click Run prediction to evaluate the input profile.')
            with c2:
                render_empty_state('tabular_grid', 'TabNet From Scratch', 'Side-by-side baseline prediction will appear here.')
    else:
        render_empty_state('tabular_grid', 'TabNet belum tersedia', 'Ekspor artefak tabular Modul 5 untuk mengaktifkan perbandingan dua model.')

    st.write('')
    with st.expander('Historical benchmark & evaluation charts (6,586 test rows)'):
        tl_rec = MODEL_EVAL['TabNet TL']
        sc_rec = MODEL_EVAL['TabNet Scratch']
        st.markdown(
            f'<div class="eval-kpi-grid">'
            f'<div class="eval-kpi"><small>TL Accuracy</small><strong>{tl_rec["accuracy"]:.2%}</strong></div>'
            f'<div class="eval-kpi"><small>Scratch Accuracy</small><strong>{sc_rec["accuracy"]:.2%}</strong></div>'
            f'<div class="eval-kpi"><small>TL Macro F1</small><strong>{tl_rec["f1"]:.4f}</strong></div>'
            f'<div class="eval-kpi"><small>Scratch Macro F1</small><strong>{sc_rec["f1"]:.4f}</strong></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        cm_a, cm_b = st.columns(2, gap='medium')
        with cm_a:
            st.markdown('<div class="section-index-tag">TABNET TRANSFER LEARNING</div>', unsafe_allow_html=True)
            st.markdown(confusion_matrix_html('TabNet TL'), unsafe_allow_html=True)
        with cm_b:
            st.markdown('<div class="section-index-tag">TABNET FROM SCRATCH</div>', unsafe_allow_html=True)
            st.markdown(confusion_matrix_html('TabNet Scratch'), unsafe_allow_html=True)
        st.write('')
        st.markdown(training_curves_html('TabNet TL'), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# PAGE 04 — EXTRA EXPERIMENT (Digits 8x8 + Flask Integration)
# ---------------------------------------------------------------------------
else:
    flask_online = check_flask_online(FLASK_URL)
    can_predict_digits = flask_online or extra_joblib_ready
    status_txt = 'Flask API Ready' if flask_online else ('Local Model Ready' if extra_joblib_ready else 'Unavailable')

    render_page_header(
        '04 / EXTRA EXPERIMENT',
        'Recognize handwritten digits.',
        'Toggle pixels on the 8 × 8 matrix or load a held-out Digits sample.',
        can_predict_digits,
        ready_text=status_txt,
    )

    if 'digit_pixels' not in st.session_state:
        st.session_state['digit_pixels'] = list(EXTRA_SAMPLES[0]['pixels'])

    def toggle_pixel(idx: int) -> None:
        arr = list(st.session_state['digit_pixels'])
        arr[idx] = 0.0 if arr[idx] > 0 else 16.0
        st.session_state['digit_pixels'] = arr
        st.session_state.pop('digit_result', None)

    def clear_digits() -> None:
        st.session_state['digit_pixels'] = [0.0] * 64
        st.session_state['digit_sample_sel'] = 'Custom grid'
        st.session_state.pop('digit_result', None)

    def on_digit_sample_change() -> None:
        choice = st.session_state.get('digit_sample_sel', 'Custom grid')
        if choice == 'Custom grid':
            st.session_state['digit_pixels'] = [0.0] * 64
        else:
            s_idx = int(choice.split('#')[1].split(' ')[0]) - 1
            st.session_state['digit_pixels'] = list(EXTRA_SAMPLES[s_idx]['pixels'])
        st.session_state.pop('digit_result', None)

    sample_options = [f'Sample #{i + 1} — Digit {s["label"]}' for i, s in enumerate(EXTRA_SAMPLES)] + ['Custom grid']

    col_left, col_right = st.columns([1.05, 1], gap='large')

    with col_left:
        with st.container(border=True):
            st.selectbox(
                'Load held-out test sample',
                sample_options,
                index=0,
                key='digit_sample_sel',
                on_change=on_digit_sample_change,
            )

            pixels = st.session_state['digit_pixels']
            with st.container(key='digit_interactive_grid'):
                for r in range(8):
                    row_cols = st.columns(8)
                    for c in range(8):
                        idx = r * 8 + c
                        is_lit = pixels[idx] > 0
                        with row_cols[c]:
                            st.button(
                                '■' if is_lit else '·',
                                key=f'px_{idx}',
                                type='primary' if is_lit else 'secondary',
                                on_click=toggle_pixel,
                                args=(idx,),
                            )

            active_px = sum(1 for v in pixels if v > 0)
            st.markdown(
                f'<div class="meta-caption-row">'
                f'<span>Active pixels: {active_px} / 64</span>'
                f'<span>Range: 0–16</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

            b_p, b_c = st.columns([1.6, 1], gap='small')
            with b_p:
                do_digit = st.button(
                    'Predict',
                    key='digit_predict_btn',
                    type='primary',
                    disabled=(not can_predict_digits or active_px == 0),
                    width='stretch',
                )
            with b_c:
                st.button('Clear', key='digit_clear_btn', type='secondary', on_click=clear_digits, width='stretch')

            if flask_online:
                st.write('')
                st.link_button('Open standalone Flask workspace  ↗', FLASK_URL, width='stretch')
            else:
                st.caption(f'Server Flask belum aktif pada `{FLASK_URL}`. Prediksi di halaman ini dijalankan melalui artefak `extra/digits_model.joblib`.')

    with col_right:
        with st.container(border=True):
            def _predict_digits():
                if flask_online:
                    try:
                        resp = call_flask_predict(FLASK_URL, st.session_state['digit_pixels'])
                        return {f'Digit {k}': float(v) for k, v in resp['probabilities'].items()}
                    except Exception:
                        if not extra_joblib_ready:
                            raise
                extra_dir = str(ROOT / 'extra')
                if extra_dir not in sys.path:
                    sys.path.insert(0, extra_dir)
                from predict import predict as local_digit_predict
                resp = local_digit_predict(st.session_state['digit_pixels'])
                return {f'Digit {k}': float(v) for k, v in resp['probabilities'].items()}

            fp_digits = json.dumps(st.session_state['digit_pixels'])
            res = (
                run_inference('digit_result', fp_digits, do_digit, _predict_digits)
                if (can_predict_digits and active_px > 0)
                else None
            )
            if res is not None:
                render_prediction_panel(res[1], res[2], dl_key='digits_logreg_prediction', tone='blue')
            else:
                render_empty_state(
                    'digit_matrix',
                    'Awaiting 8 × 8 digit input',
                    'Click pixels on the 8 × 8 matrix or pick a test sample, then click Predict.',
                )

    st.write('')
    with st.expander('Evaluation metrics & confusion matrix (360 test samples)'):
        st.markdown(
            f'<div class="eval-kpi-grid">'
            f'<div class="eval-kpi"><small>Accuracy</small><strong>{EXTRA_METRICS["accuracy"]:.2%}</strong></div>'
            f'<div class="eval-kpi"><small>Precision</small><strong>{EXTRA_METRICS["report"]["macro avg"]["precision"]:.4f}</strong></div>'
            f'<div class="eval-kpi"><small>Recall</small><strong>{EXTRA_METRICS["report"]["macro avg"]["recall"]:.4f}</strong></div>'
            f'<div class="eval-kpi"><small>Macro F1</small><strong>{EXTRA_METRICS["macro_f1"]:.4f}</strong></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown(confusion_matrix_html('Digits (Extra)'), unsafe_allow_html=True)

render_footer()
st.markdown('</div>', unsafe_allow_html=True)
