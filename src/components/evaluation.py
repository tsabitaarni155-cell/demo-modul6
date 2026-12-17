import html
from pathlib import Path
import streamlit as st
from components.charts import confusion_matrix_html, training_curves_html


def _select_eval_model(name: str) -> None:
    st.session_state['studio_eval_selected'] = name


def render_evaluation_section(model_eval: dict, root_dir: Path) -> None:
    st.markdown(
        '<section class="studio-section" id="evaluation-section">'
        '<div class="section-head-split">'
        '<div>'
        '<span class="section-index-tag">02 / TOLOK UKUR HISTORIS</span>'
        '<h2 class="section-title">Evaluasi model. <span class="muted">Catatan notebook Modul 5.</span></h2>'
        '<p class="section-sub">Metrik pengujian pada data uji (test set) asli masing-masing eksperimen, terpisah dari hasil inferensi baru.</p>'
        '</div>'
        '</div>'
        '</section>',
        unsafe_allow_html=True,
    )

    names = list(model_eval.keys())
    if 'studio_eval_selected' not in st.session_state or st.session_state['studio_eval_selected'] not in names:
        st.session_state['studio_eval_selected'] = names[0]

    selected = st.session_state['studio_eval_selected']

    with st.container(key='eval_pill_bar'):
        pill_cols = st.columns(len(names), gap='small')
        for idx, (col_p, m_name) in enumerate(zip(pill_cols, names)):
            with col_p:
                st.button(
                    m_name,
                    key=f'eval_tab_{idx}',
                    type='primary' if selected == m_name else 'secondary',
                    on_click=_select_eval_model,
                    args=(m_name,),
                    width='stretch',
                )

    rec = model_eval[selected]

    st.markdown(
        f'<div class="eval-kpi-grid">'
        f'<div class="eval-kpi"><small>Akurasi Uji</small><strong>{rec["accuracy"]:.2%}</strong></div>'
        f'<div class="eval-kpi"><small>Presisi Makro</small><strong>{rec["precision"]:.4f}</strong></div>'
        f'<div class="eval-kpi"><small>Recall Makro</small><strong>{rec["recall"]:.4f}</strong></div>'
        f'<div class="eval-kpi"><small>Macro F1</small><strong>{rec["f1"]:.4f}</strong></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    c_cm, c_info = st.columns([1.15, 1], gap='large', vertical_alignment='center')
    with c_cm:
        st.markdown(confusion_matrix_html(selected), unsafe_allow_html=True)
    with c_info:
        st.markdown(
            f'<div class="eval-summary-panel">'
            f'<div class="section-index-tag" style="margin-bottom:6px">{html.escape(rec["task"]).upper()}</div>'
            f'<h3 class="eval-model-heading">{html.escape(selected)}</h3>'
            f'<p class="eval-model-desc">{html.escape(rec["note"])}</p>'
            f'<div class="eval-spec-list">'
            f'<div><span>Dataset</span><strong>{html.escape(rec["dataset"])}</strong></div>'
            f'<div><span>Pembagian Uji</span><strong>{rec["test_n"]:,} sampel</strong></div>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        curves = training_curves_html(selected)
        if curves or rec.get('arch_summary'):
            with st.expander('Kurva pelatihan & catatan arsitektur'):
                if curves:
                    st.markdown(curves, unsafe_allow_html=True)
                st.caption(rec.get('arch_summary', ''))
