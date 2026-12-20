import base64
import gc
import hashlib
import html
import importlib
import io
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from time import perf_counter

import streamlit as st
from PIL import Image, ImageOps

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _ensure_fresh_local_modules() -> None:
    """Reload local UI submodules if their source changed on disk (prevents Streamlit Cloud hot-reload ImportError)."""
    for mod_name in (
        'components.icons',
        'components.charts',
        'components.navigation',
        'components.hero',
        'components.model_directory',
        'components.evaluation',
        'components.prediction_result',
    ):
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        mod_file = getattr(mod, '__file__', None)
        if not mod_file:
            continue
        try:
            mtime = os.path.getmtime(mod_file)
        except OSError:
            continue
        if getattr(mod, '__mlstudio_mtime__', None) != mtime:
            importlib.reload(mod)
            mod.__mlstudio_mtime__ = mtime


_ensure_fresh_local_modules()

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
    tokenize_text,
)
from components.charts import confusion_matrix_html, evaluation_table_html, training_curves_html
from components.evaluation import render_evaluation_section
from components.hero import render_hero
from components.icons import hex_model_icon_svg
from components.model_directory import render_model_directory
from components.navigation import navigate_to, render_floating_navigation, render_footer
from components.prediction_result import (
    render_empty_state,
    render_prediction_panel,
    render_token_chips,
)

st.set_page_config(
    page_title='ML Studio — Ruang Kerja Model Interaktif',
    layout='wide',
    initial_sidebar_state='collapsed',
)

ASSETS = SRC_DIR / 'assets'
SAMPLES_DIR = ASSETS / 'samples'
FLASK_URL = os.environ.get('FLASK_APP_URL', 'http://127.0.0.1:5000').rstrip('/')


@st.cache_data(show_spinner=False)
def _combined_css(mtimes: tuple[float, float, float]) -> str:
    _ = mtimes
    parts = [
        (ASSETS / 'style.css').read_text(encoding='utf-8'),
        (ASSETS / 'animations.css').read_text(encoding='utf-8'),
        (ASSETS / 'responsive.css').read_text(encoding='utf-8'),
    ]
    return '\n'.join(parts)


_css_mtimes = (
    (ASSETS / 'style.css').stat().st_mtime,
    (ASSETS / 'animations.css').stat().st_mtime,
    (ASSETS / 'responsive.css').stat().st_mtime,
)
with st.container(key='ml_css_host'):
    st.markdown(f'<style>{_combined_css(_css_mtimes)}</style>', unsafe_allow_html=True)
    st.markdown('<div id="top-anchor"></div>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def _load_extra_json() -> tuple[dict, list[dict]]:
    metrics = json.loads((ROOT / 'extra' / 'metrics.json').read_text(encoding='utf-8'))
    samples = json.loads((ROOT / 'extra' / 'samples.json').read_text(encoding='utf-8'))
    return metrics, samples


EXTRA_METRICS, EXTRA_SAMPLES = _load_extra_json()

MODEL_EVAL = {
    'ResNet101': {
        'task': 'Klasifikasi gambar',
        'dataset': 'citra.zip (3 kelas)',
        'accuracy': 1.0000,
        'precision': 1.0000,
        'recall': 1.0000,
        'f1': 1.0000,
        'test_n': 378,
        'cm_path': ROOT / 'evidence' / '01_18_02.png',
        'curve_path': ROOT / 'evidence' / '01_18_00.png',
        'note': 'Transfer learning ResNet101 pada tiga kelas gestur tangan (batu, kertas, dan gunting).',
        'arch_summary': 'Input 224×224 RGB → Backbone ResNet101 beku → GlobalAveragePooling2D → Dense(128, ReLU) → Dropout(0.3) → Softmax(3).',
    },
    'BERT': {
        'task': 'Analisis sentimen',
        'dataset': 'teks.csv (3 kelas)',
        'accuracy': 0.865649,
        'precision': 0.803779,
        'recall': 0.816451,
        'f1': 0.808516,
        'test_n': 1965,
        'cm_path': ROOT / 'evidence' / '02_14_04.png',
        'curve_path': ROOT / 'evidence' / '02_14_00.png',
        'note': 'Model bert-base-uncased hasil fine-tuning 3 epoch untuk klasifikasi sentimen ulasan produk.',
        'arch_summary': 'Tokenizer WordPiece (maks. 128 token) → Encoder BERT 12-lapis → Kepala klasifikasi 3 kelas (negatif, netral, positif).',
    },
    'TabNet TL': {
        'task': 'Data tabular',
        'dataset': 'tabular.csv (2 kelas)',
        'accuracy': 0.821743,
        'precision': 0.763093,
        'recall': 0.818249,
        'f1': 0.780529,
        'weighted_f1': 0.830119,
        'test_n': 6586,
        'cm_path': ROOT / 'evidence' / '03_16_04.png',
        'curve_path': ROOT / 'evidence' / '03_16_01.png',
        'note': 'TabNet dengan pra-pelatihan tanpa pengawasan (rasio masking 0,5) dilanjutkan fine-tuning terawasi.',
        'arch_summary': '98 fitur hasil prapemrosesan (tanpa kolom ras & gender) → Encoder TabNet (n_d=16, n_a=16, n_steps=3, entmax).',
    },
    'TabNet Scratch': {
        'task': 'Data tabular',
        'dataset': 'tabular.csv (2 kelas)',
        'accuracy': 0.811570,
        'precision': 0.753966,
        'recall': 0.812650,
        'f1': 0.770825,
        'weighted_f1': 0.821210,
        'test_n': 6586,
        'cm_path': ROOT / 'evidence' / '03_16_07.png',
        'curve_path': ROOT / 'evidence' / '03_16_01.png',
        'note': 'Model pembanding TabNet dengan arsitektur identik yang dilatih langsung dari awal tanpa pra-pelatihan.',
        'arch_summary': '98 fitur hasil prapemrosesan → TabNetClassifier baseline pada pembagian data uji yang sama (6.586 baris).',
    },
    'Digits (Ekstra)': {
        'task': 'Pengenalan angka (Tambahan)',
        'dataset': 'sklearn Digits (10 kelas)',
        'accuracy': EXTRA_METRICS['accuracy'],
        'precision': EXTRA_METRICS['report']['macro avg']['precision'],
        'recall': EXTRA_METRICS['report']['macro avg']['recall'],
        'f1': EXTRA_METRICS['macro_f1'],
        'test_n': EXTRA_METRICS['test_size'],
        'cm_path': ROOT / 'extra' / 'confusion.png',
        'curve_path': None,
        'note': 'Pipeline StandardScaler + Logistic Regression pada citra angka tulisan tangan berukuran 8 × 8 piksel.',
        'arch_summary': '64 fitur intensitas piksel (0–16) → StandardScaler → LogisticRegression (max_iter=2000).',
    },
}

IMAGE_SAMPLES = [
    ('Rock', 'Batu', SAMPLES_DIR / 'rock.png'),
    ('Paper', 'Kertas', SAMPLES_DIR / 'paper.png'),
    ('Scissors', 'Gunting', SAMPLES_DIR / 'scissors.png'),
]

TEXT_SAMPLES = {
    'Positif': 'This product is amazing. The quality is excellent and I am very satisfied with my purchase.',
    'Netral': 'The package arrived yesterday and contains a keyboard and a USB cable.',
    'Negatif': 'The product stopped working after two days. I am very disappointed with the quality.',
}

TABULAR_LABELS = {
    'age': 'Usia',
    'education': 'Tingkat Pendidikan',
    'educational-num': 'Lama Pendidikan (Tahun)',
    'marital-status': 'Status Pernikahan',
    'relationship': 'Peran Rumah Tangga',
    'native-country': 'Negara Asal',
    'workclass': 'Sektor Pekerjaan',
    'occupation': 'Jenis Pekerjaan',
    'hours-per-week': 'Jam Kerja per Minggu',
    'capital-gain': 'Keuntungan Modal (Capital Gain)',
    'capital-loss': 'Kerugian Modal (Capital Loss)',
    'fnlwgt': 'Bobot Sampel Sensus',
}

TABULAR_GROUPS = [
    ('01', 'Pendidikan & Data Pribadi', ['age', 'education', 'educational-num', 'marital-status', 'relationship', 'native-country']),
    ('02', 'Pekerjaan', ['workclass', 'occupation', 'hours-per-week']),
    ('03', 'Keuangan', ['capital-gain', 'capital-loss', 'fnlwgt']),
]

TABULAR_PRESETS = {
    'Profil Default (Median / Modus Dataset)': {
        'age': 37, 'workclass': 'Private', 'fnlwgt': 178100, 'education': 'Some-college',
        'educational-num': 10, 'marital-status': 'Married-civ-spouse', 'occupation': 'Prof-specialty',
        'relationship': 'Husband', 'capital-gain': 0, 'capital-loss': 0,
        'hours-per-week': 40, 'native-country': 'United-States',
    },
    'Sampel A — Doktor, Eksekutif, 60 jam/minggu': {
        'age': 67, 'workclass': 'Private', 'fnlwgt': 366425, 'education': 'Doctorate',
        'educational-num': 16, 'marital-status': 'Divorced', 'occupation': 'Exec-managerial',
        'relationship': 'Not-in-family', 'capital-gain': 99999, 'capital-loss': 0,
        'hours-per-week': 60, 'native-country': 'United-States',
    },
    'Sampel B — Sarjana, Eksekutif, 40 jam/minggu': {
        'age': 31, 'workclass': 'Private', 'fnlwgt': 174201, 'education': 'Bachelors',
        'educational-num': 13, 'marital-status': 'Married-civ-spouse', 'occupation': 'Exec-managerial',
        'relationship': 'Husband', 'capital-gain': 0, 'capital-loss': 0,
        'hours-per-week': 40, 'native-country': 'United-States',
    },
    'Sampel C — Mahasiswa/Diploma, Jasa, 40 jam/minggu': {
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
    raise ValueError(f'Jenis model tidak dikenal: {kind}')


def image_bundle():
    return _heavy_model_bundle('image')


def text_bundle():
    return _heavy_model_bundle('text')


@st.cache_resource(max_entries=1, show_spinner=False)
def tab_bundle():
    return load_tabular()


@st.cache_data(show_spinner=False)
def data_uri(path_str: str, mime: str = 'image/png') -> str:
    return f'data:{mime};base64,' + base64.b64encode(Path(path_str).read_bytes()).decode()


def status_pill_html(is_ready: bool, ready_label: str = 'Artefak siap', pending_label: str = 'File belum lengkap') -> str:
    cls = 'ready' if is_ready else 'pending'
    label = ready_label if is_ready else pending_label
    return f'<span class="studio-status {cls}"><span class="s-dot" aria-hidden="true"></span>{html.escape(label)}</span>'


def render_page_header(
    model_tag: str,
    title: str,
    subtitle: str,
    is_ready: bool,
    icon_kind: str = 'image',
    ready_text: str = 'Artefak siap',
    pending_text: str = 'File belum lengkap',
) -> None:
    with st.container(key='ws_back_row'):
        st.button(
            '← Kembali ke daftar',
            key='back_to_list_btn',
            type='secondary',
            on_click=navigate_to,
            args=('Overview',),
        )
    st.markdown(
        f'<header class="ws-page-header">'
        f'<div class="ws-head-identity">'
        f'<div class="ws-head-hex">{hex_model_icon_svg(icon_kind, size=50)}</div>'
        f'<div>'
        f'<span class="section-index-tag">{html.escape(model_tag)}</span>'
        f'<h1>{html.escape(title)}</h1>'
        f'<p>{html.escape(subtitle)}</p>'
        f'</div>'
        f'</div>'
        f'<div>{status_pill_html(is_ready, ready_label=ready_text, pending_label=pending_text)}</div>'
        f'</header>',
        unsafe_allow_html=True,
    )


def run_inference(state_key: str, fingerprint: str, trigger: bool, fn, scan_placeholder=None):
    state = st.session_state.get(state_key)
    if trigger:
        st.session_state.pop(state_key, None)
        try:
            if scan_placeholder is not None:
                scan_placeholder.markdown(
                    '<div class="active-scan-bar" role="status"><span>Memindai &amp; menjalankan inferensi ResNet101...</span></div>',
                    unsafe_allow_html=True,
                )
            with st.spinner('Menjalankan inferensi model...'):
                t0 = perf_counter()
                output = fn()
                elapsed = perf_counter() - t0
            state = (fingerprint, output, elapsed)
            st.session_state[state_key] = state
        except Exception as err:
            st.error(f'Inferensi gagal: {err}')
            return None
        finally:
            if scan_placeholder is not None:
                scan_placeholder.empty()
    return state if state and state[0] == fingerprint else None


def render_model_details_toggle(kind: str, eval_key: str, info: dict) -> None:
    rec = MODEL_EVAL[eval_key]
    st.markdown('<div class="ws-section-divider"></div>', unsafe_allow_html=True)
    with st.expander(f'Detail dataset, prapemrosesan, & evaluasi historis {eval_key}', expanded=False):
        with st.container(key=f'detail_reveal_{kind}'):
            st.caption('Sumber: metrik pengujian historis dari notebook Modul 5 (terpisah dari prediksi input baru).')
            st.markdown(
                f'<div class="eval-kpi-grid">'
                f'<div class="eval-kpi"><small>Akurasi Uji</small><strong>{rec["accuracy"]:.2%}</strong></div>'
                f'<div class="eval-kpi"><small>Presisi Makro</small><strong>{rec["precision"]:.4f}</strong></div>'
                f'<div class="eval-kpi"><small>Recall Makro</small><strong>{rec["recall"]:.4f}</strong></div>'
                f'<div class="eval-kpi"><small>Macro F1</small><strong>{rec["f1"]:.4f}</strong></div>'
                f'</div>'
                f'<div class="eval-meta-strip">'
                f'<span><strong>Dataset:</strong> {html.escape(rec["dataset"])} ({rec["test_n"]:,} sampel uji)</span>'
                f'<span><strong>Pipeline:</strong> {html.escape(rec["arch_summary"])}</span>'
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
                st.caption(rec['note'])
            st.markdown(evaluation_table_html(eval_key), unsafe_allow_html=True)
            if not info['ready']:
                missing = ', '.join(info['missing_files']) if info['missing_files'] else '; '.join(info['errors'])
                st.caption(f"Status artefak: belum lengkap ({missing}). Gunakan `{info['export_notebook']}` untuk mengekspor artefak.")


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
# App State & Navigation
# ---------------------------------------------------------------------------
if 'nav_page' not in st.session_state:
    st.session_state['nav_page'] = 'Overview'

active_page = st.session_state['nav_page']
nav_seq = st.session_state.get('nav_seq', 0)
extra_joblib_ready = (ROOT / 'extra' / 'digits_model.joblib').is_file()

render_floating_navigation(active_page)
_page_stage = st.container(key=f'page_stage_{active_page}_{nav_seq}')
_page_stage.__enter__()

# ---------------------------------------------------------------------------
# HALAMAN 00 — BERANDA (OVERVIEW)
# ---------------------------------------------------------------------------
if active_page == 'Overview':
    ready_map = {k: inspect_artifact(k)['ready'] for k in ('image', 'text', 'tabular')}
    render_hero()
    render_model_directory(ready_map, extra_joblib_ready)
    render_evaluation_section(MODEL_EVAL, ROOT)


# ---------------------------------------------------------------------------
# HALAMAN 01 — KLASIFIKASI GAMBAR (ResNet101)
# ---------------------------------------------------------------------------
elif active_page == 'Image':
    info_img = inspect_artifact('image')
    available = info_img['ready']

    render_page_header(
        'RESNET101',
        'Klasifikasi gambar',
        'Kenali gestur batu, kertas, atau gunting.',
        available,
        icon_kind='image',
    )

    if 'img_ver' not in st.session_state:
        st.session_state['img_ver'] = 0
    if 'selected_img_sample' not in st.session_state:
        st.session_state['selected_img_sample'] = None
    if 'img_rot' not in st.session_state:
        st.session_state['img_rot'] = 0
    if 'img_last_upload_hash' not in st.session_state:
        st.session_state['img_last_upload_hash'] = None

    def pick_img_sample(name: str) -> None:
        st.session_state['img_ver'] += 1
        st.session_state['selected_img_sample'] = name
        st.session_state['img_rot'] = 0
        st.session_state['img_last_upload_hash'] = None
        st.session_state.pop('image_result', None)

    def reset_image_workspace() -> None:
        st.session_state['img_ver'] += 1
        st.session_state['selected_img_sample'] = None
        st.session_state['img_rot'] = 0
        st.session_state['img_last_upload_hash'] = None
        st.session_state.pop('image_result', None)

    def rotate_uploaded_image(delta: int) -> None:
        st.session_state['img_rot'] = (int(st.session_state.get('img_rot', 0)) + delta) % 360
        st.session_state.pop('image_result', None)

    col_left, col_right = st.columns([45, 55], gap='large')

    with col_left:
        with st.container(border=True):
            st.markdown(
                '<div class="field-kicker">SAMPEL DATASET</div>',
                unsafe_allow_html=True,
            )
            uploader_key = f'img_uploader_{st.session_state["img_ver"]}'
            has_pending_upload = st.session_state.get(uploader_key) is not None
            with st.container(key='img_sample_strip'):
                s_cols = st.columns(3, gap='small')
                active_sample_preview = None if has_pending_upload else st.session_state['selected_img_sample']
                for col_s, (s_key, s_label, s_path) in zip(s_cols, IMAGE_SAMPLES):
                    with col_s:
                        if s_path.is_file():
                            uri = data_uri(str(s_path), 'image/png')
                            sel_cls = 'selected' if active_sample_preview == s_key else ''
                            st.markdown(
                                f'<div class="sample-thumb-card {sel_cls}">'
                                f'<img src="{uri}" alt="Sampel {html.escape(s_label)}">'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
                            st.button(
                                s_label,
                                key=f'use_sample_{s_key}',
                                type='primary' if active_sample_preview == s_key else 'secondary',
                                on_click=pick_img_sample,
                                args=(s_key,),
                                width='stretch',
                            )

            uploaded = st.file_uploader(
                'Atau unggah gambar gestur (PNG, JPG, WEBP)',
                type=['png', 'jpg', 'jpeg', 'webp'],
                key=uploader_key,
            )

            img = None
            fingerprint = None
            preview_uri = None
            meta_line = ''
            active_sample = st.session_state['selected_img_sample'] if uploaded is None else None

            if uploaded is not None:
                try:
                    raw = uploaded.getvalue()
                    raw_hash = hashlib.sha256(raw).hexdigest()
                    if st.session_state.get('img_last_upload_hash') != raw_hash:
                        st.session_state['img_last_upload_hash'] = raw_hash
                        st.session_state['img_rot'] = 0
                        st.session_state['selected_img_sample'] = None
                        st.session_state.pop('image_result', None)

                    base_img = Image.open(io.BytesIO(raw))
                    base_img.load()
                    orig_mode = base_img.mode
                    prepared = ImageOps.exif_transpose(base_img).convert('RGB')

                    rot_deg = int(st.session_state.get('img_rot', 0)) % 360
                    with st.container(key='img_prep_controls'):
                        rc1, rc2, rc3 = st.columns([1, 1, 1.4], gap='small', vertical_alignment='center')
                        with rc1:
                            st.button(
                                'Putar kiri 90°',
                                key='img_rot_left',
                                type='secondary',
                                on_click=rotate_uploaded_image,
                                args=(90,),
                                width='stretch',
                            )
                        with rc2:
                            st.button(
                                'Putar kanan 90°',
                                key='img_rot_right',
                                type='secondary',
                                on_click=rotate_uploaded_image,
                                args=(-90,),
                                width='stretch',
                            )
                        with rc3:
                            pad_square = st.toggle(
                                'Bingkai persegi putih',
                                key=f'img_pad_{st.session_state["img_ver"]}_{raw_hash[:8]}',
                                value=False,
                            )

                    if rot_deg:
                        prepared = prepared.rotate(rot_deg, expand=True, fillcolor=(255, 255, 255))
                    if pad_square and prepared.width != prepared.height:
                        side = max(prepared.width, prepared.height)
                        canvas = Image.new('RGB', (side, side), (255, 255, 255))
                        canvas.paste(prepared, ((side - prepared.width) // 2, (side - prepared.height) // 2))
                        prepared = canvas

                    img = prepared
                    fingerprint = f'{raw_hash}:rot={rot_deg}:pad={int(pad_square)}'
                    if rot_deg or pad_square:
                        buf = io.BytesIO()
                        prepared.save(buf, format='PNG')
                        preview_uri = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()
                    else:
                        mime = uploaded.type or 'image/png'
                        preview_uri = f'data:{mime};base64,' + base64.b64encode(raw).decode()
                    prep_tags = []
                    if rot_deg:
                        prep_tags.append(f'putar {rot_deg}°')
                    if pad_square:
                        prep_tags.append('bingkai persegi')
                    extra_tag = f' · {", ".join(prep_tags)}' if prep_tags else ''
                    meta_line = f'{img.width} × {img.height} px · {orig_mode} · {len(raw) / 1024:.1f} KB{extra_tag}'
                except Exception:
                    st.error('File gambar tidak valid atau rusak.')
                    img = None
            elif active_sample:
                sample_map = {k: (lbl, p) for k, lbl, p in IMAGE_SAMPLES}
                s_pair = sample_map.get(active_sample)
                if s_pair and s_pair[1].is_file():
                    s_lbl, s_path = s_pair
                    raw = s_path.read_bytes()
                    img = Image.open(io.BytesIO(raw))
                    img.load()
                    fingerprint = hashlib.sha256(raw).hexdigest()
                    preview_uri = data_uri(str(s_path), 'image/png')
                    meta_line = f'Sampel {s_lbl} · {img.width} × {img.height} px · RGB'

            if img is not None and preview_uri is not None:
                st.markdown(
                    f'<div class="image-preview-stage">'
                    f'<img src="{preview_uri}" alt="Pratinjau gambar gestur">'
                    f'</div>'
                    f'<div class="meta-caption-row"><span>{html.escape(meta_line)}</span></div>',
                    unsafe_allow_html=True,
                )

            st.caption(
                'Dataset latih Modul 5 berisi gestur tangan tegak ke atas pada latar putih polos. '
                'Untuk foto baru yang horizontal atau bukan persegi, gunakan Putar 90° / Bingkai persegi putih sebelum prediksi.'
            )

            scan_slot = st.empty()

            b_pred, b_rst = st.columns([1.6, 1], gap='small')
            with b_pred:
                do_predict = st.button(
                    'Klasifikasikan gambar',
                    key='img_predict_btn',
                    type='primary',
                    disabled=(not available or img is None),
                    width='stretch',
                )
            with b_rst:
                st.button(
                    'Atur ulang',
                    key='img_reset_btn',
                    type='secondary',
                    on_click=reset_image_workspace,
                    width='stretch',
                )

    with col_right:
        res = (
            run_inference(
                'image_result',
                fingerprint,
                do_predict,
                lambda: predict_image(image_bundle(), img),
                scan_placeholder=scan_slot,
            )
            if (available and img is not None)
            else None
        )
        if res is not None:
            with st.container(border=True):
                render_prediction_panel(res[1], res[2], dl_key='prediksi_resnet101')
        else:
            sub_msg = (
                'Unggah foto gestur batu, kertas, atau gunting atau pilih sampel dataset, lalu klik Klasifikasikan gambar.'
                if available
                else 'Artefak ResNet101 belum lengkap. Pratinjau sampel tetap tersedia.'
            )
            render_empty_state('image_scan', 'Belum ada prediksi', sub_msg)

    render_model_details_toggle('image', 'ResNet101', info_img)


# ---------------------------------------------------------------------------
# HALAMAN 02 — ANALISIS SENTIMEN (BERT)
# ---------------------------------------------------------------------------
elif active_page == 'Text':
    info_txt = inspect_artifact('text')
    available = info_txt['ready']

    render_page_header(
        'BERT',
        'Analisis sentimen',
        'Uji sentimen ulasan berbahasa Inggris.',
        available,
        icon_kind='text',
    )

    if 'txt_body' not in st.session_state:
        st.session_state['txt_body'] = ''

    def load_text_sample(kind_label: str) -> None:
        st.session_state['txt_body'] = TEXT_SAMPLES[kind_label]
        st.session_state.pop('text_result', None)

    def clear_text_workspace() -> None:
        st.session_state['txt_body'] = ''
        st.session_state.pop('text_result', None)

    col_left, col_right = st.columns([45, 55], gap='large')

    with col_left:
        with st.container(border=True):
            st.markdown('<div class="field-kicker">CONTOH ULASAN (INGGRIS)</div>', unsafe_allow_html=True)
            sc1, sc2, sc3 = st.columns(3, gap='small')
            for col_b, label_k in zip((sc1, sc2, sc3), ('Positif', 'Netral', 'Negatif')):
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

            user_text = st.text_area(
                'Tulis ulasan dalam bahasa Inggris',
                key='txt_body',
                height=180,
                max_chars=5000,
                placeholder='Contoh: This product is amazing and the build quality is solid...',
            )
            chars = len(user_text)
            words = len(user_text.split()) if user_text.strip() else 0
            st.markdown(
                f'<div class="meta-caption-row">'
                f'<span>{chars} / 5.000 karakter</span>'
                f'<span>{words} kata</span>'
                f'<span>Batas tokenizer: maks. 128 token WordPiece</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

            st.caption(
                'Model BERT dilatih pada ulasan produk berbahasa Inggris (`teks.csv`); '
                'jumlah token WordPiece berbeda dari jumlah karakter.'
            )

            b_run, b_clr = st.columns([1.6, 1], gap='small')
            with b_run:
                do_analyze = st.button(
                    'Analisis',
                    key='txt_predict_btn',
                    type='primary',
                    disabled=(not available or not user_text.strip()),
                    width='stretch',
                )
            with b_clr:
                st.button(
                    'Hapus',
                    key='txt_clear_btn',
                    type='secondary',
                    on_click=clear_text_workspace,
                    width='stretch',
                )

    with col_right:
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
            with st.container(border=True):
                payload, elapsed = res[1], res[2]
                if isinstance(payload, tuple) and len(payload) == 3:
                    probs, tokens, max_len = payload
                else:
                    probs, tokens, max_len = payload, [], 128
                render_prediction_panel(probs, elapsed, dl_key='sentimen_bert', sentiment_mode=True)
                if tokens:
                    if st.toggle('Lihat token asli WordPiece BERT', key='bert_tokens_toggle', value=False):
                        render_token_chips(tokens, max_len)
        else:
            sub_msg = (
                'Pilih contoh ulasan atau ketik ulasan berbahasa Inggris.'
                if available
                else 'Artefak BERT belum lengkap. Editor teks tetap dapat dicoba.'
            )
            render_empty_state('text_tokens', 'Belum ada analisis', sub_msg)

    render_model_details_toggle('text', 'BERT', info_txt)


# ---------------------------------------------------------------------------
# HALAMAN 03 — DATA TABULAR (TabNet TL vs From Scratch)
# ---------------------------------------------------------------------------
elif active_page == 'Tabular':
    info_tab = inspect_artifact('tabular')
    available = info_tab['ready']

    render_page_header(
        'TABNET',
        'Data tabular',
        'Bandingkan dua model pada data yang sama.',
        available,
        icon_kind='tabular',
    )

    if 'tab_ver' not in st.session_state:
        st.session_state['tab_ver'] = 0

    def reset_tabular_workspace() -> None:
        st.session_state['tab_ver'] += 1
        st.session_state.pop('tabular_result', None)

    if available:
        meta = metadata('tabular')
        preset_names = list(TABULAR_PRESETS.keys())

        def on_tab_preset_change() -> None:
            st.session_state.pop('tabular_result', None)

        ctrl_l, ctrl_r = st.columns([3.5, 1], vertical_alignment='bottom')
        with ctrl_l:
            preset_key = st.selectbox(
                'Pilih profil sampel data',
                preset_names,
                key=f'tab_preset_{st.session_state["tab_ver"]}',
                on_change=on_tab_preset_change,
            )
        with ctrl_r:
            st.button('Atur ulang', key='tab_top_reset', type='secondary', on_click=reset_tabular_workspace, width='stretch')

        preset_idx = preset_names.index(preset_key)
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
            grouped.append(('04', 'Fitur Lainnya', extra_cols))

        vals = {}
        form_scope = f'{st.session_state["tab_ver"]}_{preset_idx}'
        with st.form(f'studio_tab_form_{form_scope}'):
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
                    field_key = f'tab_f_{form_scope}_{col_name}'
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
                                    key=field_key,
                                )
                            else:
                                vals[col_name] = st.number_input(
                                    friendly,
                                    min_value=float(n_info['min']),
                                    max_value=float(n_info['max']),
                                    value=clamped,
                                    key=field_key,
                                )
                        else:
                            opts = meta['categorical'][col_name]
                            opt_idx = opts.index(preset[col_name]) if col_name in preset and preset[col_name] in opts else 0
                            vals[col_name] = st.selectbox(friendly, opts, index=opt_idx, key=field_key)

            st.write('')
            do_tab = st.form_submit_button('Jalankan prediksi', type='primary', width='stretch')

        fingerprint = json.dumps(vals, sort_keys=True)
        res = run_inference('tabular_result', fingerprint, do_tab, lambda: predict_tabular(tab_bundle(), vals))

        if res is not None:
            outputs, elapsed = res[1], res[2]
            tl_probs = outputs.get('Transfer learning', {})
            sc_probs = outputs.get('From scratch', {})
            tl_top = max(tl_probs.items(), key=lambda x: x[1])[0] if tl_probs else ''
            sc_top = max(sc_probs.items(), key=lambda x: x[1])[0] if sc_probs else ''
            same = tl_top == sc_top

            dot_color = '#2D6E4E' if same else '#993E28'
            summary_txt = (
                f'Kedua model memprediksi kelas yang sama ({tl_top}) pada profil ini.'
                if same
                else f'Kedua model menghasilkan kelas berbeda: Transfer Learning ({tl_top}) dan From Scratch ({sc_top}).'
            )
            st.markdown(
                f'<div class="agreement-pill">'
                f'<span style="width:8px;height:8px;border-radius:50%;background:{dot_color};display:inline-block" aria-hidden="true"></span>'
                f'<span>{html.escape(summary_txt)} &nbsp;&middot;&nbsp; Durasi aktual: {elapsed * 1000:.1f} ms</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

            col_tl, col_sc = st.columns(2, gap='large')
            with col_tl:
                with st.container(border=True):
                    st.markdown(
                        '<div class="field-kicker accent">PRA-PELATIHAN + FINE-TUNING</div>'
                        '<h3 class="sub-card-title">TabNet Transfer Learning</h3>',
                        unsafe_allow_html=True,
                    )
                    render_prediction_panel(
                        tl_probs,
                        None,
                        dl_key='tabnet_transfer_learning',
                        tone='clay',
                        fixed_class_order=['<=50K', '>50K'],
                    )
            with col_sc:
                with st.container(border=True):
                    st.markdown(
                        '<div class="field-kicker">PELATIHAN DARI AWAL</div>'
                        '<h3 class="sub-card-title">TabNet From Scratch</h3>',
                        unsafe_allow_html=True,
                    )
                    render_prediction_panel(
                        sc_probs,
                        None,
                        dl_key='tabnet_from_scratch',
                        tone='charcoal',
                        fixed_class_order=['<=50K', '>50K'],
                    )
            st.caption(
                'Tujuan simulasi akademik: perbandingan dua model Adult Income (atribut ras & gender dikecualikan), '
                'bukan keputusan pendapatan individual. Probabilitas lebih tinggi pada satu baris tidak otomatis berarti akurasi lebih tinggi secara umum.'
            )
        else:
            render_empty_state(
                'tabular_grid',
                'Belum ada perbandingan',
                'Pilih profil sampel atau ubah fitur, lalu klik Jalankan prediksi untuk membandingkan kedua TabNet.',
            )
    else:
        render_empty_state('tabular_grid', 'Artefak TabNet belum lengkap', 'Ekspor artefak tabular Modul 5 untuk mengaktifkan pengujian.')

    st.markdown('<div class="ws-section-divider"></div>', unsafe_allow_html=True)
    with st.expander('Detail dataset, prapemrosesan, & perbandingan evaluasi historis TabNet (6.586 data uji)', expanded=False):
        with st.container(key='detail_reveal_tabular'):
            tl_rec = MODEL_EVAL['TabNet TL']
            sc_rec = MODEL_EVAL['TabNet Scratch']
            st.caption('Sumber: metrik pengujian historis notebook Modul 5 pada pembagian data uji yang sama (atribut ras dan gender dikecualikan; imputer, OneHotEncoder, dan StandardScaler berasal dari data latih).')
            st.markdown(
                f'<div class="eval-kpi-grid">'
                f'<div class="eval-kpi"><small>Akurasi TL</small><strong>{tl_rec["accuracy"]:.2%}</strong></div>'
                f'<div class="eval-kpi"><small>Akurasi Scratch</small><strong>{sc_rec["accuracy"]:.2%}</strong></div>'
                f'<div class="eval-kpi"><small>Macro F1 TL</small><strong>{tl_rec["f1"]:.4f}</strong></div>'
                f'<div class="eval-kpi"><small>Macro F1 Scratch</small><strong>{sc_rec["f1"]:.4f}</strong></div>'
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
            st.markdown(training_curves_html('TabNet TL'), unsafe_allow_html=True)
            st.markdown(evaluation_table_html('TabNet TL'), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# HALAMAN 04 — PENGENALAN ANGKA (TAMBAHAN · Digits 8x8 + Flask)
# ---------------------------------------------------------------------------
else:
    flask_online = check_flask_online(FLASK_URL)
    can_predict_digits = flask_online or extra_joblib_ready
    if flask_online:
        status_txt = 'Server Flask aktif'
    elif extra_joblib_ready:
        status_txt = 'Server Flask tidak aktif · fallback lokal siap'
    else:
        status_txt = 'Model belum dimuat'

    render_page_header(
        'LOGISTIC REGRESSION · TAMBAHAN',
        'Pengenalan angka',
        'Kenali angka tulisan tangan pada kisi 8 × 8.',
        can_predict_digits,
        icon_kind='digits',
        ready_text=status_txt,
        pending_text='Model belum dimuat',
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
        st.session_state['digit_sample_sel'] = 'Kanvas kustom'
        st.session_state.pop('digit_result', None)

    def on_digit_sample_change() -> None:
        choice = st.session_state.get('digit_sample_sel', 'Kanvas kustom')
        if choice == 'Kanvas kustom':
            st.session_state['digit_pixels'] = [0.0] * 64
        else:
            s_idx = int(choice.split('#')[1].split(' ')[0]) - 1
            st.session_state['digit_pixels'] = list(EXTRA_SAMPLES[s_idx]['pixels'])
        st.session_state.pop('digit_result', None)

    sample_options = [f'Sampel #{i + 1} — Angka {s["label"]}' for i, s in enumerate(EXTRA_SAMPLES)] + ['Kanvas kustom']

    col_left, col_right = st.columns([45, 55], gap='large')

    with col_left:
        with st.container(border=True):
            st.selectbox(
                'Pilih sampel data uji Digits',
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
                f'<span>Piksel aktif: {active_px} / 64</span>'
                f'<span>Intensitas: 0–16</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

            b_p, b_c = st.columns([1.6, 1], gap='small')
            with b_p:
                do_digit = st.button(
                    'Prediksi Angka',
                    key='digit_predict_btn',
                    type='primary',
                    disabled=(not can_predict_digits or active_px == 0),
                    width='stretch',
                )
            with b_c:
                st.button('Bersihkan', key='digit_clear_btn', type='secondary', on_click=clear_digits, width='stretch')

            is_local_flask_url = ('127.0.0.1' in FLASK_URL) or ('localhost' in FLASK_URL)
            is_cloud_runtime = bool(os.environ.get('STREAMLIT_SHARING_MODE') or os.environ.get('STREAMLIT_CLOUD'))
            if flask_online and not (is_cloud_runtime and is_local_flask_url):
                st.link_button('Buka halaman Flask terpisah  ↗', FLASK_URL, width='stretch')
                st.caption(f'Jalur inferensi aktif: Server Flask ({FLASK_URL}).')
            elif flask_online:
                st.caption('Jalur inferensi aktif: Server Flask internal.')
            elif extra_joblib_ready:
                st.caption('Server Flask tidak aktif. Jalur inferensi aktif: fallback lokal `extra/digits_model.joblib`.')
            else:
                st.caption('Tombol dinonaktifkan: server Flask tidak aktif dan file `extra/digits_model.joblib` tidak ditemukan.')

    with col_right:
        def _predict_digits():
            if flask_online:
                try:
                    resp = call_flask_predict(FLASK_URL, st.session_state['digit_pixels'])
                    st.session_state['digit_last_route'] = 'Server Flask'
                    return {f'Angka {k}': float(v) for k, v in resp['probabilities'].items()}
                except Exception:
                    if not extra_joblib_ready:
                        raise
            extra_dir = str(ROOT / 'extra')
            if extra_dir not in sys.path:
                sys.path.insert(0, extra_dir)
            from predict import predict as local_digit_predict
            resp = local_digit_predict(st.session_state['digit_pixels'])
            st.session_state['digit_last_route'] = 'Fallback lokal (extra/digits_model.joblib)'
            return {f'Angka {k}': float(v) for k, v in resp['probabilities'].items()}

        fp_digits = json.dumps(st.session_state['digit_pixels'])
        res = (
            run_inference('digit_result', fp_digits, do_digit, _predict_digits)
            if (can_predict_digits and active_px > 0)
            else None
        )
        if res is not None:
            with st.container(border=True):
                route_lbl = st.session_state.get('digit_last_route', 'Fallback lokal')
                st.caption(f'Dilayani melalui: {route_lbl}')
                render_prediction_panel(res[1], res[2], dl_key='prediksi_digits_logreg', tone='clay')
        else:
            render_empty_state(
                'digit_matrix',
                'Belum ada prediksi',
                'Pilih sampel uji Digits atau nyalakan piksel pada kisi 8 × 8, lalu klik Prediksi Angka.',
            )

    st.markdown('<div class="ws-section-divider"></div>', unsafe_allow_html=True)
    with st.expander('Detail dataset, evaluasi historis, & matriks kebingungan Digits (360 sampel uji)', expanded=False):
        with st.container(key='detail_reveal_digits'):
            st.caption('Sumber: metrik pengujian historis `extra/metrics.json` (pipeline StandardScaler + LogisticRegression).')
            st.markdown(
                f'<div class="eval-kpi-grid">'
                f'<div class="eval-kpi"><small>Akurasi Uji</small><strong>{EXTRA_METRICS["accuracy"]:.2%}</strong></div>'
                f'<div class="eval-kpi"><small>Presisi Makro</small><strong>{EXTRA_METRICS["report"]["macro avg"]["precision"]:.4f}</strong></div>'
                f'<div class="eval-kpi"><small>Recall Makro</small><strong>{EXTRA_METRICS["report"]["macro avg"]["recall"]:.4f}</strong></div>'
                f'<div class="eval-kpi"><small>Macro F1</small><strong>{EXTRA_METRICS["macro_f1"]:.4f}</strong></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.markdown(confusion_matrix_html('Digits (Ekstra)'), unsafe_allow_html=True)
            st.markdown(evaluation_table_html('Digits (Ekstra)'), unsafe_allow_html=True)

_page_stage.__exit__(None, None, None)
render_footer()
