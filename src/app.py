import base64
import hashlib
import html
import io
import json
import os
from pathlib import Path
from time import perf_counter

import pandas as pd
import streamlit as st
from PIL import Image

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

st.set_page_config(
    page_title='ML Lab — Model Workspace',
    layout='wide',
    initial_sidebar_state='expanded',
)

ASSETS = Path(__file__).resolve().parent / 'assets'
SAMPLES_DIR = ASSETS / 'samples'
FLASK_URL = os.environ.get('FLASK_APP_URL', 'http://127.0.0.1:5000').rstrip('/')

st.markdown('<style>' + (ASSETS / 'style.css').read_text(encoding='utf-8') + '</style>', unsafe_allow_html=True)

NAV_ITEMS = [
    ('Overview', 'Overview'),
    ('Image Classification', 'Image'),
    ('Text Classification', 'Text'),
    ('Tabular Classification', 'Tabular'),
    ('Extra Experiment', 'Extra'),
]

EXTRA_METRICS = json.loads((ROOT / 'extra' / 'metrics.json').read_text(encoding='utf-8'))
EXTRA_SAMPLES = json.loads((ROOT / 'extra' / 'samples.json').read_text(encoding='utf-8'))

# Ground-truth evaluation metrics from original Module 5 notebooks and local Digits run
MODEL_EVAL = {
    'ResNet101': {
        'task': 'Image Classification',
        'dataset': 'citra.zip (3 kelas)',
        'accuracy': 1.0000,
        'precision': 1.0000,
        'recall': 1.0000,
        'f1': 1.0000,
        'test_n': 378,
        'cm': '01_18_02.png',
        'curve': '01_18_00.png',
        'kind': 'image',
        'page': 'Image',
    },
    'BERT': {
        'task': 'Text Sentiment',
        'dataset': 'teks.csv (3 kelas)',
        'accuracy': 0.865649,
        'precision': 0.803779,
        'recall': 0.816451,
        'f1': 0.808516,
        'test_n': 1965,
        'cm': '02_14_04.png',
        'curve': '02_14_00.png',
        'kind': 'text',
        'page': 'Text',
    },
    'TabNet Transfer Learning': {
        'task': 'Tabular Classification',
        'dataset': 'tabular.csv (2 kelas)',
        'accuracy': 0.821743,
        'precision': 0.763093,
        'recall': 0.818249,
        'f1': 0.780529,
        'weighted_f1': 0.830119,
        'test_n': 6586,
        'cm': '03_16_04.png',
        'curve': '03_16_01.png',
        'kind': 'tabular',
        'page': 'Tabular',
    },
    'TabNet From Scratch': {
        'task': 'Tabular Classification',
        'dataset': 'tabular.csv (2 kelas)',
        'accuracy': 0.811570,
        'precision': 0.753966,
        'recall': 0.812650,
        'f1': 0.770825,
        'weighted_f1': 0.821210,
        'test_n': 6586,
        'cm': '03_16_07.png',
        'curve': '03_16_01.png',
        'kind': 'tabular',
        'page': 'Tabular',
    },
    'Logistic Regression (Digits)': {
        'task': 'Digit Recognition (Flask)',
        'dataset': 'sklearn Digits (10 kelas)',
        'accuracy': EXTRA_METRICS['accuracy'],
        'precision': EXTRA_METRICS['report']['macro avg']['precision'],
        'recall': EXTRA_METRICS['report']['macro avg']['recall'],
        'f1': EXTRA_METRICS['macro_f1'],
        'test_n': EXTRA_METRICS['test_size'],
        'cm': None,
        'curve': None,
        'kind': 'extra',
        'page': 'Extra',
    },
}

IMAGE_SAMPLES = {
    'Unggah gambar sendiri': None,
    'Sampel dataset: Paper': SAMPLES_DIR / 'paper.png',
    'Sampel dataset: Rock': SAMPLES_DIR / 'rock.png',
    'Sampel dataset: Scissors': SAMPLES_DIR / 'scissors.png',
}

TEXT_SAMPLES = {
    'Tulis sendiri': '',
    'Contoh positif (keyboard)': 'This keyboard feels great, the keys are responsive, and it works perfectly.',
    'Contoh negatif (mouse)': 'The mouse stopped working after two days and the scroll wheel is unresponsive.',
    'Contoh netral (headset)': 'It arrived on time and looks as described, though the cable is slightly long.',
}

# Real rows printed in evidence/03_original_outputs.txt (CELL 4)
TABULAR_PRESETS = {
    'Default dataset': {},
    'Sampel asli #1 (Usia 67, Doctorate, 60 jam)': {
        'age': 67, 'workclass': 'Private', 'fnlwgt': 366425, 'education': 'Doctorate',
        'educational-num': 16, 'marital-status': 'Divorced', 'occupation': 'Exec-managerial',
        'relationship': 'Not-in-family', 'capital-gain': 99999, 'capital-loss': 0,
        'hours-per-week': 60, 'native-country': 'United-States',
    },
    'Sampel asli #2 (Usia 31, Bachelors, 40 jam)': {
        'age': 31, 'workclass': 'Private', 'fnlwgt': 174201, 'education': 'Bachelors',
        'educational-num': 13, 'marital-status': 'Married-civ-spouse', 'occupation': 'Exec-managerial',
        'relationship': 'Husband', 'capital-gain': 0, 'capital-loss': 0,
        'hours-per-week': 40, 'native-country': 'United-States',
    },
    'Sampel asli #3 (Usia 25, Some-college, 40 jam)': {
        'age': 25, 'workclass': 'State-gov', 'fnlwgt': 149248, 'education': 'Some-college',
        'educational-num': 10, 'marital-status': 'Never-married', 'occupation': 'Other-service',
        'relationship': 'Not-in-family', 'capital-gain': 0, 'capital-loss': 0,
        'hours-per-week': 40, 'native-country': 'United-States',
    },
}

TABULAR_GROUPS = [
    ('Demografi & Pendidikan', ['age', 'education', 'educational-num', 'marital-status', 'relationship', 'native-country']),
    ('Pekerjaan', ['workclass', 'occupation', 'hours-per-week']),
    ('Finansial & Bobot Sensus', ['capital-gain', 'capital-loss', 'fnlwgt']),
]


@st.cache_resource
def image_bundle():
    return load_image()


@st.cache_resource
def text_bundle():
    return load_text()


@st.cache_resource
def tab_bundle():
    return load_tabular()


@st.cache_data
def data_uri(path_str: str, mime: str = 'image/png') -> str:
    return f'data:{mime};base64,' + base64.b64encode(Path(path_str).read_bytes()).decode()


def markup(html_str: str) -> None:
    st.markdown(html_str, unsafe_allow_html=True)


def esc(val) -> str:
    return html.escape(str(val), quote=True)


def navigate(page_key: str) -> None:
    st.session_state['nav_page'] = page_key


def dot(ok: bool) -> str:
    return '<span class="dot ok"></span>' if ok else '<span class="dot warn"></span>'


def digit_grid_html(pixels: list[float]) -> str:
    cells = ''.join(
        f'<i style="background:rgb({v},{v},{v})"></i>'
        for v in (round(p * 255 / 16) for p in pixels)
    )
    return f'<div class="digit-grid" aria-hidden="true">{cells}</div>'


def page_header(title: str, subtitle: str, right_tag: str = '') -> None:
    markup(
        f'<div class="dash-header">'
        f'<div><h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div>'
        f'<div class="dash-header-right">{esc(right_tag)}</div>'
        f'</div>'
    )


def checkpoint_bar(kind: str) -> bool:
    info = inspect_artifact(kind)
    ok = info['ready']
    label = 'Checkpoint & preprocessing tervalidasi' if ok else 'Checkpoint belum siap'
    if ok:
        detail = 'Seluruh file artefak dan schema preprocessing lulus pemeriksaan otomatis.'
    elif info['missing_files']:
        detail = f"File belum ditemukan di artifacts/{kind}/: {', '.join(info['missing_files'])}."
    else:
        detail = info['errors'][0]

    pill = f'<span class="pill {"ok" if ok else ""}">{dot(ok)}{"READY" if ok else "BELUM SIAP"}</span>'
    markup(
        f'<div class="ckpt-bar {"ok" if ok else ""}">'
        f'<div><strong>{label}</strong><span>{esc(detail)}</span></div>'
        f'{pill}'
        f'</div>'
    )
    for w in info['warnings']:
        st.warning(w)
    for e in info['errors']:
        st.error(e)

    with st.expander('Pemeriksaan otomatis artefak & instruksi ekspor'):
        rows = ''.join(
            f'<tr><td><code>{esc(fname)}</code></td>'
            f'<td>{"Tersedia" if exists else "Belum ada"}</td>'
            f'<td class="num">{f"{size / 1024:.1f} KB" if exists else "—"}</td></tr>'
            for fname, exists, size in info['files']
        )
        markup(
            '<div class="bento-table-wrap" style="margin-bottom:10px"><table class="bento-table">'
            '<thead><tr><th>File Wajib</th><th>Status</th><th class="num">Ukuran</th></tr></thead>'
            f'<tbody>{rows}</tbody></table></div>'
        )
        if ok:
            st.json(info['metadata'])
        else:
            st.markdown(
                f"Jalankan notebook ekspor `{info['export_notebook']}` di Google Colab (GPU disarankan), "
                f"ekstrak ZIP hasilnya ke root proyek sehingga file masuk ke `artifacts/{kind}/`, lalu restart Streamlit."
            )
    return ok


def empty_output(title: str, message: str) -> None:
    icon = (
        '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#61748A" '
        'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="9"/><path d="M12 8v4"/><path d="M12 16h.01"/></svg>'
    )
    markup(f'<div class="empty-state">{icon}<strong>{esc(title)}</strong><p>{esc(message)}</p></div>')


def render_bars(items: list[tuple[str, float]], top_highlight: bool = True) -> None:
    rows = []
    for idx, (lbl, val) in enumerate(items):
        pct = max(0.0, min(100.0, val * 100.0))
        fill_cls = 'bar-fill' if (not top_highlight or idx == 0) else 'bar-fill muted'
        rows.append(
            f'<div class="bar-row">'
            f'<span class="bar-label">{esc(lbl)}</span>'
            f'<div class="bar-track"><div class="{fill_cls}" style="width:{pct:.2f}%"></div></div>'
            f'<span class="bar-val">{val:.2%}</span>'
            f'</div>'
        )
    markup('<div class="chart-wrap">' + ''.join(rows) + '</div>')


def render_prediction(values: dict[str, float], elapsed: float | None, dl_key: str, sentiment: bool = False) -> None:
    ranked = sorted(values.items(), key=lambda pair: pair[1], reverse=True)
    top_lbl, top_prob = ranked[0]
    cls = 'pred-box'
    if sentiment:
        low = top_lbl.lower()
        if low == 'positive':
            cls += ' pos'
        elif low == 'negative':
            cls += ' neg'
        elif low == 'neutral':
            cls += ' neu'

    time_txt = f'<span>Waktu inferensi: {elapsed * 1000:.1f} ms</span>' if elapsed is not None else ''
    markup(
        f'<div class="{cls}">'
        f'<small>Predicted Class</small>'
        f'<strong>{esc(top_lbl)}</strong>'
        f'<div class="pred-meta"><span>Confidence: {top_prob:.2%}</span>{time_txt}</div>'
        f'</div>'
    )
    render_bars(ranked, top_highlight=True)
    st.download_button(
        'Unduh probabilitas (.csv)',
        pd.DataFrame(ranked, columns=['class', 'probability']).to_csv(index=False),
        file_name=f'{dl_key}.csv',
        mime='text/csv',
        key=dl_key,
    )


def run_prediction(state_key: str, fingerprint: str, trigger: bool, fn):
    state = st.session_state.get(state_key)
    if trigger:
        st.session_state.pop(state_key, None)
        try:
            with st.spinner('Memuat model dan menjalankan inferensi...'):
                t0 = perf_counter()
                out = fn()
                elapsed = perf_counter() - t0
            state = (fingerprint, out, elapsed)
            st.session_state[state_key] = state
        except Exception as err:
            st.error(f'Inferensi gagal: {err}')
            return None
    return state if state and state[0] == fingerprint else None


def svg_grouped_bar_chart(series_a: tuple[str, list[float]], series_b: tuple[str, list[float]], labels: list[str]) -> str:
    """Clean inline SVG grouped bar chart matching soft blue-gray Bento system."""
    w, h = 560, 210
    pad_l, pad_r, pad_t, pad_b = 40, 16, 28, 36
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    group_w = plot_w / len(labels)
    bar_w = min(28, group_w * 0.30)

    lines = []
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = pad_t + plot_h * (1.0 - tick)
        lines.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#D1DCE8" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l - 6}" y="{y + 3:.1f}" text-anchor="end" font-size="10" fill="#61748A" font-family="JetBrains Mono,monospace">{int(tick * 100)}%</text>')

    bars = []
    for i, lbl in enumerate(labels):
        cx = pad_l + group_w * (i + 0.5)
        va, vb = series_a[1][i], series_b[1][i]
        ha, hb = plot_h * va, plot_h * vb
        ya, yb = pad_t + plot_h - ha, pad_t + plot_h - hb
        xa, xb = cx - bar_w - 2, cx + 2
        bars.append(f'<rect x="{xa:.1f}" y="{ya:.1f}" width="{bar_w:.1f}" height="{ha:.1f}" rx="4" fill="#234A80"/>')
        bars.append(f'<text x="{xa + bar_w / 2:.1f}" y="{ya - 4:.1f}" text-anchor="middle" font-size="9.5" fill="#15263D" font-family="JetBrains Mono,monospace">{va * 100:.1f}</text>')
        bars.append(f'<rect x="{xb:.1f}" y="{yb:.1f}" width="{bar_w:.1f}" height="{hb:.1f}" rx="4" fill="#8EAED5"/>')
        bars.append(f'<text x="{xb + bar_w / 2:.1f}" y="{yb - 4:.1f}" text-anchor="middle" font-size="9.5" fill="#61748A" font-family="JetBrains Mono,monospace">{vb * 100:.1f}</text>')
        bars.append(f'<text x="{cx:.1f}" y="{h - 12}" text-anchor="middle" font-size="10.5" fill="#15263D" font-family="Inter,sans-serif">{esc(lbl)}</text>')

    legend = (
        f'<rect x="{pad_l}" y="6" width="10" height="10" rx="2" fill="#234A80"/>'
        f'<text x="{pad_l + 15}" y="15" font-size="10.5" fill="#15263D" font-family="Inter,sans-serif">{esc(series_a[0])}</text>'
        f'<rect x="{pad_l + 165}" y="6" width="10" height="10" rx="2" fill="#8EAED5"/>'
        f'<text x="{pad_l + 180}" y="15" font-size="10.5" fill="#15263D" font-family="Inter,sans-serif">{esc(series_b[0])}</text>'
    )
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Perbandingan evaluasi TabNet">'
        f'{legend}{"".join(lines)}{"".join(bars)}</svg>'
    )


# ---------------------------------------------------------------------------
# Sidebar Navigation (Compact, Collapsible, No Fake Profiles/Menus)
# ---------------------------------------------------------------------------
if 'nav_page' not in st.session_state:
    st.session_state['nav_page'] = 'Overview'

active_page = st.session_state['nav_page']
ready_map = {k: ready(k) for k in ('image', 'text', 'tabular')}
ready_count = sum(ready_map.values())
extra_ready = (ROOT / 'extra' / 'digits_model.joblib').is_file()

with st.sidebar:
    markup(
        '<div class="sb-brand">'
        '<div class="sb-mark">ML</div>'
        '<div><div class="sb-title">ML Lab</div><div class="sb-sub">Model Workspace</div></div>'
        '</div>'
    )
    markup('<div class="sb-group-label">Menu</div>')
    for idx, (label, key) in enumerate(NAV_ITEMS):
        st.button(
            label,
            key=f'nav_{idx}',
            type='primary' if active_page == key else 'secondary',
            on_click=navigate,
            args=(key,),
            width='stretch',
        )

    sb_rows = ''.join(
        f'<div class="sb-status-row"><span class="sb-status-left">{dot(ok)}{lbl}</span><span class="sb-status-val">{tag}</span></div>'
        for lbl, ok, tag in [
            ('ResNet101', ready_map['image'], 'Ready' if ready_map['image'] else 'Pending'),
            ('BERT', ready_map['text'], 'Ready' if ready_map['text'] else 'Pending'),
            ('TabNet', ready_map['tabular'], 'Ready' if ready_map['tabular'] else 'Pending'),
            ('Digits', extra_ready, 'Local' if extra_ready else 'Missing'),
        ]
    )
    markup(
        f'<div class="sb-footer">'
        f'<div class="sb-group-label" style="margin:0 0 6px">Status Checkpoint</div>'
        f'{sb_rows}'
        f'<div class="sb-meta">Machine Learning — Module 06<br>Informatika UMM</div>'
        f'</div>'
    )


# ---------------------------------------------------------------------------
# 1. OVERVIEW — Compact Asymmetric Bento Dashboard
# ---------------------------------------------------------------------------
if active_page == 'Overview':
    page_header(
        'Model Workspace',
        'Ringkasan deployment model Modul 5 dan eksperimen tambahan Flask.',
        'MODULE 06 · INFERENCE ONLY',
    )

    # Row 1: 3 Asymmetric Summary Widgets
    c1, c2, c3 = st.columns([1.05, 1.4, 1.15], gap='medium')
    with c1:
        markup(
            '<div class="bento-card">'
            '<div class="bento-label"><span>Module 5 Models</span><span>3 TUGAS</span></div>'
            '<div class="bento-kpi">04</div>'
            '<div class="bento-sub">ResNet101, BERT, TabNet TL, dan TabNet From Scratch.</div>'
            '</div>'
        )
    with c2:
        status_note = (
            'Semua checkpoint Modul 5 siap untuk inferensi langsung.'
            if ready_count == 3
            else 'Checkpoint Modul 5 belum diekspor ke folder artifacts/.'
        )
        markup(
            f'<div class="bento-card navy">'
            f'<div class="bento-label"><span>Deployment Status</span><span>ARTIFACTS</span></div>'
            f'<div class="bento-kpi">{ready_count} / 3</div>'
            f'<div class="bento-sub">{status_note}</div>'
            f'</div>'
        )
    with c3:
        markup(
            f'<div class="bento-card">'
            f'<div class="bento-label"><span>Extra Experiment</span><span>FLASK</span></div>'
            f'<div class="bento-kpi">{EXTRA_METRICS["accuracy"]:.2%}</div>'
            f'<div class="bento-sub">Logistic Regression (Digits) · Macro F1 {EXTRA_METRICS["macro_f1"]:.4f} ({EXTRA_METRICS["test_size"]} test).</div>'
            f'</div>'
        )

    st.write('')

    # Row 2: 55:45 Asymmetric Model Workspace
    col_models, col_eval = st.columns([1.22, 1], gap='medium')

    with col_models:
        with st.container(border=True):
            markup('<div class="widget-head"><h3>Model Modul 5</h3><span>PILIH UNTUK PENGUJIAN</span></div>')
            paper_uri = data_uri(str(SAMPLES_DIR / 'paper.png'), 'image/png') if (SAMPLES_DIR / 'paper.png').is_file() else data_uri(str(ASSETS / 'gestures.webp'), 'image/webp')

            mod5_list = [
                ('ResNet101', 'Image Classification · 3 kelas', f'<img src="{paper_uri}" alt="Paper gesture">', ready_map['image'], 'Image', 'open_m1'),
                ('BERT', 'Text Sentiment · 3 kelas', '<div class="thumb-tok">[CLS]<br>BERT</div>', ready_map['text'], 'Text', 'open_m2'),
                ('TabNet Transfer Learning', 'Tabular Income · Pretrained', '<div class="thumb-grid"><i class="hi"></i><i></i><i class="hi"></i><i></i><i class="hi"></i><i></i><i class="hi"></i><i class="hi"></i><i></i></div>', ready_map['tabular'], 'Tabular', 'open_m3'),
                ('TabNet From Scratch', 'Tabular Income · Baseline', '<div class="thumb-grid"><i></i><i class="hi"></i><i></i><i class="hi"></i><i></i><i class="hi"></i><i></i><i></i><i class="hi"></i></div>', ready_map['tabular'], 'Tabular', 'open_m4'),
            ]

            for name, subtitle, thumb, is_ok, target, btn_key in mod5_list:
                r_left, r_btn = st.columns([3.2, 1.15], vertical_alignment='center')
                with r_left:
                    pill = f'<span class="pill {"ok" if is_ok else ""}">{dot(is_ok)}{"Ready" if is_ok else "Pending"}</span>'
                    markup(
                        f'<div class="model-row">'
                        f'<div class="model-thumb">{thumb}</div>'
                        f'<div class="model-info"><strong>{esc(name)}</strong><span>{esc(subtitle)}</span></div>'
                        f'{pill}'
                        f'</div>'
                    )
                with r_btn:
                    st.button('Open Model', key=btn_key, on_click=navigate, args=(target,), width='stretch')

    with col_eval:
        with st.container(border=True):
            markup('<div class="widget-head"><h3>Evaluasi Model</h3><span>HASIL ASLI NOTEBOOK</span></div>')
            sel_model = st.selectbox('Pilih model', list(MODEL_EVAL.keys()), key='ov_eval_model', label_visibility='collapsed')
            rec = MODEL_EVAL[sel_model]
            metric_view = st.segmented_control(
                'Metrik',
                ['Semua Metrik', 'Accuracy', 'Precision', 'Recall', 'F1'],
                default='Semua Metrik',
                key='ov_metric_view',
                label_visibility='collapsed',
            ) or 'Semua Metrik'

            all_metrics = [
                ('Accuracy', rec['accuracy']),
                ('Macro Precision', rec['precision']),
                ('Macro Recall', rec['recall']),
                ('Macro F1', rec['f1']),
            ]
            if metric_view == 'Semua Metrik':
                render_bars(all_metrics, top_highlight=False)
            else:
                key_map = {'Accuracy': 'accuracy', 'Precision': 'precision', 'Recall': 'recall', 'F1': 'f1'}
                val = rec[key_map[metric_view]]
                render_bars([(metric_view, val)], top_highlight=True)

            markup(
                f'<div class="meta-inline">'
                f'<span><b>Dataset:</b> {esc(rec["dataset"])}</span>'
                f'<span><b>Test set:</b> {rec["test_n"]:,}</span>'
                f'</div>'
            )
            st.caption('Metrik diambil dari evaluasi masing-masing dataset; tidak dibandingkan sebagai peringkat antar tugas berbeda.')

    st.write('')

    # Row 3: Supporting Experiment (Selected Model Visual + Direct Flask Access)
    col_sup_left, col_sup_right = st.columns([1.4, 1], gap='medium')

    with col_sup_left:
        with st.container(border=True):
            markup('<div class="widget-head"><h3>Bukti Evaluasi Notebook</h3><span>FILTER PER MODEL</span></div>')
            f_col1, f_col2 = st.columns([1.2, 1])
            with f_col1:
                vis_model = st.selectbox('Model', ['ResNet101', 'BERT', 'TabNet Transfer Learning', 'TabNet From Scratch'], key='ov_vis_model', label_visibility='collapsed')
            with f_col2:
                vis_type = st.radio('Tipe visual', ['Confusion Matrix', 'Kurva Training'], horizontal=True, key='ov_vis_type', label_visibility='collapsed')

            chosen = MODEL_EVAL[vis_model]
            img_file = chosen['cm'] if vis_type == 'Confusion Matrix' else chosen['curve']
            st.image(str(ROOT / 'evidence' / img_file), caption=f'{vis_model} — {vis_type} (output asli notebook)', width='stretch')

    with col_sup_right:
        with st.container(border=True):
            markup('<div class="widget-head"><h3>Extra Experiment — Flask</h3><span>DIGITS 8 &times; 8</span></div>')
            sample0 = EXTRA_SAMPLES[0]
            markup(
                '<div style="display:flex;align-items:center;gap:14px;margin-bottom:12px">'
                f'{digit_grid_html(sample0["pixels"])}'
                f'<div style="font-size:12.5px;color:#61748A;line-height:1.55">'
                f'<strong style="color:#15263D;display:block;font-size:14px">Logistic Regression</strong>'
                f'Accuracy: <b style="color:#15263D">{EXTRA_METRICS["accuracy"]:.2%}</b><br>'
                f'Macro F1: <b style="color:#15263D">{EXTRA_METRICS["macro_f1"]:.4f}</b><br>'
                f'Status: <b style="color:#287C60">{"Model lokal siap" if extra_ready else "Model tidak ditemukan"}</b>'
                f'</div></div>'
            )
            st.link_button('Buka Server Flask  ↗', FLASK_URL, type='primary', width='stretch')
            st.button('Detail Extra Experiment', key='ov_open_extra', on_click=navigate, args=('Extra',), width='stretch')


# ---------------------------------------------------------------------------
# 2. IMAGE CLASSIFICATION — ResNet101
# ---------------------------------------------------------------------------
elif active_page == 'Image':
    page_header(
        'Image Classification',
        'Klasifikasi gesture tangan (paper, rock, scissors) menggunakan ResNet101.',
        'RESNET101 · 224 × 224 RGB',
    )

    available = checkpoint_bar('image')

    if 'img_ver' not in st.session_state:
        st.session_state['img_ver'] = 0

    col_in, col_out = st.columns([1.15, 1], gap='medium')

    with col_in:
        with st.container(border=True):
            markup('<div class="widget-head"><h3>Input Gambar</h3><span>UPLOAD ATAU SAMPEL</span></div>')
            sample_choice = st.selectbox('Sampel dataset asli', list(IMAGE_SAMPLES.keys()), key=f'img_sample_{st.session_state["img_ver"]}')
            uploaded = st.file_uploader(
                'Unggah foto gesture tangan (PNG, JPG, WEBP)',
                type=['png', 'jpg', 'jpeg', 'webp'],
                key=f'img_up_{st.session_state["img_ver"]}',
            )

            img = None
            fingerprint = None
            source_label = ''

            if uploaded is not None:
                try:
                    raw = uploaded.getvalue()
                    img = Image.open(io.BytesIO(raw))
                    img.load()
                    fingerprint = hashlib.sha256(raw).hexdigest()
                    source_label = uploaded.name
                    fmt = img.format or uploaded.type or 'Unknown'
                    size_kb = len(raw) / 1024.0
                except Exception:
                    st.error('File gambar rusak atau tidak dapat dibaca.')
                    img = None
            elif IMAGE_SAMPLES[sample_choice] is not None and IMAGE_SAMPLES[sample_choice].is_file():
                sample_path = IMAGE_SAMPLES[sample_choice]
                raw = sample_path.read_bytes()
                img = Image.open(io.BytesIO(raw))
                img.load()
                fingerprint = hashlib.sha256(raw).hexdigest()
                source_label = sample_choice
                fmt = img.format or 'PNG'
                size_kb = len(raw) / 1024.0

            if img is not None:
                st.image(img, caption=source_label, width=320)
                markup(
                    f'<div class="meta-inline">'
                    f'<span><b>Resolusi:</b> {img.width} &times; {img.height} px</span>'
                    f'<span><b>Format:</b> {esc(fmt)}</span>'
                    f'<span><b>Mode:</b> {esc(img.mode)}</span>'
                    f'<span><b>Ukuran:</b> {size_kb:.1f} KB</span>'
                    f'</div>'
                )
            else:
                st.caption('Unggah gambar atau pilih sampel dataset asli di atas untuk memulai.')

            b1, b2 = st.columns([1.6, 1])
            with b1:
                do_predict = st.button('Predict', type='primary', disabled=(not available or img is None), width='stretch')
            with b2:
                if st.button('Reset', type='secondary', width='stretch'):
                    st.session_state['img_ver'] += 1
                    st.session_state.pop('image_result', None)
                    st.rerun()

    with col_out:
        with st.container(border=True):
            markup('<div class="widget-head"><h3>Hasil Prediksi</h3><span>RESNET101 OUTPUT</span></div>')
            res = (
                run_prediction('image_result', fingerprint, do_predict, lambda: predict_image(image_bundle(), img))
                if (available and img is not None)
                else None
            )
            if res is not None:
                render_prediction(res[1], res[2], dl_key='resnet101_pred')
            else:
                empty_output(
                    'Belum ada prediksi',
                    'Pilih sampel atau unggah gambar lalu klik Predict. Hasil hanya ditampilkan setelah inferensi berjalan.',
                )

    with st.expander('Evaluasi & Arsitektur Model (Notebook Modul 5)', expanded=False):
        t_eval, t_arch = st.tabs(['Confusion Matrix & Kurva', 'Arsitektur & Metrik'])
        with t_eval:
            e1, e2 = st.columns([1.35, 1])
            with e1:
                st.image(str(ROOT / 'evidence' / '01_18_00.png'), caption='Kurva training & validation (10 epoch)', width='stretch')
            with e2:
                st.image(str(ROOT / 'evidence' / '01_18_02.png'), caption='Confusion matrix test set (378 gambar)', width='stretch')
        with t_arch:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric('Test Accuracy', '100.00%')
            m2.metric('Macro Precision', '1.0000')
            m3.metric('Macro Recall', '1.0000')
            m4.metric('Macro F1', '1.0000')
            markup(
                '<div class="chart-wrap" style="margin-top:10px">'
                '<svg viewBox="0 0 880 86" width="100%" role="img" aria-label="Arsitektur ResNet101">'
                '<style>.b{fill:#F2F5F9;stroke:#B2C3D6;stroke-width:1.2}.bp{fill:#15263D}.t{font:600 11.5px Inter,sans-serif;fill:#15263D}.tw{font:600 11.5px Inter,sans-serif;fill:#F2F5F9}.s{font:400 10px JetBrains Mono,monospace;fill:#61748A}.sw{font:400 10px JetBrains Mono,monospace;fill:#8EAED5}.l{stroke:#61748A;stroke-width:1.3}</style>'
                '<rect class="b" x="4" y="14" width="128" height="58" rx="7"/><text class="t" x="16" y="38">Input RGB</text><text class="s" x="16" y="56">224x224x3</text>'
                '<line class="l" x1="132" y1="43" x2="156" y2="43"/>'
                '<rect class="b" x="156" y="14" width="136" height="58" rx="7"/><text class="t" x="168" y="38">Preprocess</text><text class="s" x="168" y="56">resnet_preprocess</text>'
                '<line class="l" x1="292" y1="43" x2="316" y2="43"/>'
                '<rect class="bp" x="316" y="10" width="188" height="66" rx="7"/><text class="tw" x="330" y="36">ResNet101 Backbone</text><text class="sw" x="330" y="54">Frozen · 42.66M params</text>'
                '<line class="l" x1="504" y1="43" x2="528" y2="43"/>'
                '<rect class="b" x="528" y="14" width="104" height="58" rx="7"/><text class="t" x="540" y="38">GAP 2D</text><text class="s" x="540" y="56">2048-dim</text>'
                '<line class="l" x1="632" y1="43" x2="656" y2="43"/>'
                '<rect class="b" x="656" y="14" width="106" height="58" rx="7"/><text class="t" x="668" y="38">Dense + Drop</text><text class="s" x="668" y="56">128 · 0.3</text>'
                '<line class="l" x1="762" y1="43" x2="786" y2="43"/>'
                '<rect class="bp" x="786" y="14" width="90" height="58" rx="7"/><text class="tw" x="798" y="38">Softmax</text><text class="sw" x="798" y="56">3 classes</text>'
                '</svg></div>'
            )


# ---------------------------------------------------------------------------
# 3. TEXT CLASSIFICATION — BERT
# ---------------------------------------------------------------------------
elif active_page == 'Text':
    page_header(
        'Text Classification',
        'Analisis sentimen ulasan produk bahasa Inggris (negative, neutral, positive) dengan BERT.',
        'BERT BASE UNCASED · MAX 128 TOKENS',
    )

    available = checkpoint_bar('text')

    if 'txt_body' not in st.session_state:
        st.session_state['txt_body'] = ''

    def on_text_sample():
        picked = st.session_state.get('txt_sample_sel', 'Tulis sendiri')
        st.session_state['txt_body'] = TEXT_SAMPLES[picked]
        st.session_state.pop('text_result', None)

    def clear_text():
        st.session_state['txt_body'] = ''
        st.session_state['txt_sample_sel'] = 'Tulis sendiri'
        st.session_state.pop('text_result', None)

    col_in, col_out = st.columns([1.05, 1], gap='medium')

    with col_in:
        with st.container(border=True):
            markup('<div class="widget-head"><h3>Input Teks</h3><span>ULASAN BAHASA INGGRIS</span></div>')
            st.selectbox('Pilih contoh teks', list(TEXT_SAMPLES.keys()), key='txt_sample_sel', on_change=on_text_sample)
            user_text = st.text_area(
                'Teks ulasan',
                key='txt_body',
                height=195,
                max_chars=5000,
                placeholder='Tulis atau tempel ulasan produk berbahasa Inggris...',
                label_visibility='collapsed',
            )
            char_n = len(user_text)
            word_n = len(user_text.split()) if user_text.strip() else 0
            markup(
                f'<div class="meta-inline">'
                f'<span><b>Karakter:</b> {char_n} / 5,000</span>'
                f'<span><b>Kata:</b> {word_n}</span>'
                f'<span><b>Batas token:</b> 128</span>'
                f'</div>'
            )
            b1, b2 = st.columns([1.6, 1])
            with b1:
                do_analyze = st.button(
                    'Analyze Sentiment',
                    type='primary',
                    disabled=(not available or not user_text.strip()),
                    width='stretch',
                )
            with b2:
                st.button('Clear', type='secondary', on_click=clear_text, width='stretch')

    with col_out:
        with st.container(border=True):
            markup('<div class="widget-head"><h3>Hasil Sentimen</h3><span>BERT OUTPUT</span></div>')
            res = (
                run_prediction('text_result', user_text, do_analyze, lambda: predict_text(text_bundle(), user_text))
                if (available and user_text.strip())
                else None
            )
            if res is not None:
                render_prediction(res[1], res[2], dl_key='bert_pred', sentiment=True)
                try:
                    tokens, max_len = tokenize_text(text_bundle(), user_text)
                    chips = ''.join(
                        f'<span class="tok-chip{" spec" if t in ("[CLS]", "[SEP]", "[UNK]") else ""}">{esc(t)}</span>'
                        for t in tokens
                    )
                    markup(
                        f'<div class="tok-box">'
                        f'<div class="tok-head"><span>Tokenisasi BERT Asli</span><span>{len(tokens)} / {max_len} token</span></div>'
                        f'<div class="tok-list">{chips}</div>'
                        f'</div>'
                    )
                except Exception:
                    pass
            else:
                empty_output(
                    'Belum ada hasil analisis',
                    'Masukkan teks ulasan lalu klik Analyze Sentiment. Preview token asli tampil saat tokenizer BERT tersedia.',
                )

    with st.expander('Evaluasi Model BERT (Notebook Modul 5)', expanded=False):
        m1, m2, m3, m4 = st.columns(4)
        m1.metric('Test Accuracy', '86.56%')
        m2.metric('Macro Precision', '0.8038')
        m3.metric('Macro Recall', '0.8165')
        m4.metric('Macro F1', '0.8085')
        markup(
            '<div class="bento-table-wrap" style="margin:10px 0 14px"><table class="bento-table">'
            '<thead><tr><th>Kelas</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1-Score</th><th class="num">Support</th></tr></thead>'
            '<tbody>'
            '<tr><td>negative</td><td class="num">0.6578</td><td class="num">0.7410</td><td class="num">0.6969</td><td class="num">166</td></tr>'
            '<tr><td>neutral</td><td class="num">0.8426</td><td class="num">0.7626</td><td class="num">0.8006</td><td class="num">674</td></tr>'
            '<tr><td>positive</td><td class="num">0.9110</td><td class="num">0.9458</td><td class="num">0.9280</td><td class="num">1,125</td></tr>'
            '</tbody></table></div>'
        )
        c1, c2 = st.columns([1.45, 1])
        with c1:
            st.image(str(ROOT / 'evidence' / '02_14_00.png'), caption='Kurva training & validation (3 epoch)', width='stretch')
        with c2:
            st.image(str(ROOT / 'evidence' / '02_14_04.png'), caption='Confusion matrix test set (1,965 ulasan)', width='stretch')


# ---------------------------------------------------------------------------
# 4. TABULAR CLASSIFICATION — TabNet TL vs From Scratch
# ---------------------------------------------------------------------------
elif active_page == 'Tabular':
    page_header(
        'Tabular Classification',
        'Perbandingan TabNet Transfer Learning dan From Scratch pada fitur input yang sama.',
        'TABNET · 98 PREPROCESSED FEATURES',
    )

    available = checkpoint_bar('tabular')

    if 'tab_ver' not in st.session_state:
        st.session_state['tab_ver'] = 0

    if available:
        meta = metadata('tabular')
        preset_name = st.selectbox('Muat contoh data asli (tabular.csv)', list(TABULAR_PRESETS.keys()), key=f'tab_preset_{st.session_state["tab_ver"]}')
        preset = TABULAR_PRESETS[preset_name]

        all_cols = list(meta['columns'])
        assigned = set()
        groups = []
        for g_name, g_cols in TABULAR_GROUPS:
            present = [c for c in g_cols if c in all_cols]
            if present:
                groups.append((g_name, present))
                assigned.update(present)
        rest = [c for c in all_cols if c not in assigned]
        if rest:
            groups.append(('Fitur Lainnya', rest))

        vals = {}
        with st.container(border=True):
            markup('<div class="widget-head"><h3>Input Fitur Data</h3><span>TANPA RACE &amp; GENDER</span></div>')
            with st.form(f'tab_form_{st.session_state["tab_ver"]}'):
                for g_name, g_cols in groups:
                    markup(f'<div class="form-sec">{esc(g_name)}</div>')
                    grid = st.columns(3)
                    for i, c in enumerate(g_cols):
                        with grid[i % 3]:
                            if c in meta['numeric']:
                                info = meta['numeric'][c]
                                default_val = float(preset.get(c, info['default']))
                                default_val = max(float(info['min']), min(float(info['max']), default_val))
                                vals[c] = st.number_input(c, min_value=float(info['min']), max_value=float(info['max']), value=default_val)
                            else:
                                options = meta['categorical'][c]
                                idx_opt = options.index(preset[c]) if c in preset and preset[c] in options else 0
                                vals[c] = st.selectbox(c, options, index=idx_opt)

                fb1, fb2 = st.columns([2, 1])
                with fb1:
                    do_tab = st.form_submit_button('Run Prediction', type='primary', width='stretch')
                with fb2:
                    do_reset = st.form_submit_button('Reset', type='secondary', width='stretch')

            if do_reset:
                st.session_state['tab_ver'] += 1
                st.session_state.pop('tabular_result', None)
                st.rerun()

        res = run_prediction('tabular_result', json.dumps(vals, sort_keys=True), do_tab, lambda: predict_tabular(tab_bundle(), vals))

        st.write('')
        if res is not None:
            outputs, elapsed = res[1], res[2]
            c_l, c_r = st.columns(2, gap='medium')
            for box, (m_name, probs) in zip((c_l, c_r), outputs.items()):
                with box:
                    with st.container(border=True):
                        markup(f'<div class="widget-head"><h3>TabNet — {esc(m_name)}</h3><span>{elapsed * 1000:.1f} ms</span></div>')
                        render_prediction(probs, None, dl_key=f'tab_{m_name.lower().replace(" ", "_")}')
        else:
            c_l, c_r = st.columns(2, gap='medium')
            with c_l:
                with st.container(border=True):
                    markup('<div class="widget-head"><h3>TabNet Transfer Learning</h3><span>PRETRAINED</span></div>')
                    empty_output('Menunggu input', 'Isi fitur di atas lalu klik Run Prediction.')
            with c_r:
                with st.container(border=True):
                    markup('<div class="widget-head"><h3>TabNet From Scratch</h3><span>BASELINE</span></div>')
                    empty_output('Menunggu input', 'Hasil kedua model ditampilkan berdampingan pada input yang sama.')
    else:
        c_l, c_r = st.columns(2, gap='medium')
        with c_l:
            with st.container(border=True):
                markup('<div class="widget-head"><h3>TabNet Transfer Learning</h3><span>PRETRAINED</span></div>')
                empty_output('Checkpoint TL belum tersedia', 'Ekspor preprocessor.joblib dan tabnet_tl.zip ke artifacts/tabular/.')
        with c_r:
            with st.container(border=True):
                markup('<div class="widget-head"><h3>TabNet From Scratch</h3><span>BASELINE</span></div>')
                empty_output('Checkpoint Scratch belum tersedia', 'Ekspor tabnet_scratch.zip ke artifacts/tabular/.')

    st.write('')
    # One clean comparison chart of both models from notebook
    c_chart, c_tbl = st.columns([1.25, 1], gap='medium')
    with c_chart:
        with st.container(border=True):
            markup('<div class="widget-head"><h3>Perbandingan Evaluasi Notebook</h3><span>6,586 DATA TEST</span></div>')
            tl = MODEL_EVAL['TabNet Transfer Learning']
            sc = MODEL_EVAL['TabNet From Scratch']
            svg_chart = svg_grouped_bar_chart(
                ('Transfer Learning', [tl['accuracy'], tl['precision'], tl['recall'], tl['f1'], tl['weighted_f1']]),
                ('From Scratch', [sc['accuracy'], sc['precision'], sc['recall'], sc['f1'], sc['weighted_f1']]),
                ['Accuracy', 'Precision', 'Recall', 'Macro F1', 'Weighted F1'],
            )
            markup(f'<div class="chart-wrap">{svg_chart}</div>')

    with c_tbl:
        with st.container(border=True):
            markup('<div class="widget-head"><h3>Ringkasan Skor</h3><span>+1.02 PP TL VS SCRATCH</span></div>')
            markup(
                '<div class="bento-table-wrap"><table class="bento-table">'
                '<thead><tr><th>Model</th><th class="num">Acc</th><th class="num">Macro F1</th><th class="num">Benar</th></tr></thead>'
                '<tbody>'
                '<tr><td><strong>Transfer Learning</strong></td><td class="num">82.17%</td><td class="num">0.7805</td><td class="num">5,412</td></tr>'
                '<tr><td><strong>From Scratch</strong></td><td class="num">81.16%</td><td class="num">0.7708</td><td class="num">5,345</td></tr>'
                '</tbody></table></div>'
            )
            st.caption('Simulasi akademik data historis (race & gender dikecualikan), bukan keputusan pendapatan individual.')

    with st.expander('Kurva Pembelajaran, Confusion Matrix & Feature Importance', expanded=False):
        st.image(str(ROOT / 'evidence' / '03_16_01.png'), caption='Kurva pembelajaran TabNet TL vs From Scratch', width='stretch')
        cm1, cm2 = st.columns(2)
        with cm1:
            st.image(str(ROOT / 'evidence' / '03_16_04.png'), caption='Confusion matrix — Transfer Learning', width='stretch')
        with cm2:
            st.image(str(ROOT / 'evidence' / '03_16_07.png'), caption='Confusion matrix — From Scratch', width='stretch')
        st.image(str(ROOT / 'evidence' / '03_18_05.png'), caption='Feature importance — TabNet Transfer Learning', width='stretch')


# ---------------------------------------------------------------------------
# 5. EXTRA EXPERIMENT — Flask Logistic Regression (Digits)
# ---------------------------------------------------------------------------
else:
    page_header(
        'Extra Experiment',
        'Klasifikasi angka tulisan tangan 0–9 (sklearn Digits) menggunakan Logistic Regression pada server Flask.',
        'FLASK · LOGISTIC REGRESSION',
    )

    k1, k2, k3, k4 = st.columns(4, gap='medium')
    k1.metric('Test Accuracy', f'{EXTRA_METRICS["accuracy"]:.2%}')
    k2.metric('Macro Precision', f'{EXTRA_METRICS["report"]["macro avg"]["precision"]:.4f}')
    k3.metric('Macro Recall', f'{EXTRA_METRICS["report"]["macro avg"]["recall"]:.4f}')
    k4.metric('Macro F1', f'{EXTRA_METRICS["macro_f1"]:.4f}')

    st.write('')
    c_left, c_right = st.columns([1, 1.25], gap='medium')
    with c_left:
        with st.container(border=True):
            markup('<div class="widget-head"><h3>Workspace Canvas Flask</h3><span>8 &times; 8 PIXELS</span></div>')
            idx = st.selectbox(
                'Preview sampel held-out test',
                range(len(EXTRA_SAMPLES)),
                format_func=lambda i: f'Sampel #{i + 1} — Label {EXTRA_SAMPLES[i]["label"]}',
            )
            smp = EXTRA_SAMPLES[idx]
            markup(
                '<div style="display:flex;align-items:center;gap:16px;padding:10px 0 14px">'
                f'{digit_grid_html(smp["pixels"])}'
                f'<div style="font-size:12.5px;color:#61748A;line-height:1.6">'
                f'<strong style="color:#15263D;font-size:15px;display:block">Label Asli: {smp["label"]}</strong>'
                f'Input: 64 fitur (0–16)<br>'
                f'Pipeline: StandardScaler + LogReg<br>'
                f'Endpoint: <code>{esc(FLASK_URL)}</code>'
                f'</div></div>'
            )
            st.link_button('Buka Workspace Flask  ↗', FLASK_URL, type='primary', width='stretch')
            st.code('pdm run extra', language='bash')

    with c_right:
        with st.container(border=True):
            markup('<div class="widget-head"><h3>Confusion Matrix</h3><span>360 TEST SAMPLES</span></div>')
            st.image(str(ROOT / 'extra' / 'confusion.png'), caption='Confusion matrix Logistic Regression (held-out test set)', width='stretch')
