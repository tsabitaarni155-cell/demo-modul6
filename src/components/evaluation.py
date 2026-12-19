import html
from pathlib import Path
import streamlit as st
from components.charts import confusion_matrix_html, training_curves_html


def _select_eval_model(name: str) -> None:
    st.session_state['studio_eval_selected'] = name
    st.session_state['skip_hero_anim'] = True


def render_evaluation_section(model_eval: dict, root_dir: Path) -> None:
    st.markdown(
        '<section class="studio-section" id="evaluation-section" aria-labelledby="eval-heading">'
        '<div class="section-head-split">'
        '<div>'
        '<div class="chamfer-tag-wrap"><span class="chamfer-tag">02 / EVALUASI HISTORIS</span></div>'
        '<h2 id="eval-heading" class="section-title">Evaluasi model. <span class="muted">Metrik uji notebook Modul 5.</span></h2>'
        '<p class="section-sub">Sumber: hasil evaluasi historis data uji asli setiap notebook, terpisah dari prediksi input baru.</p>'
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
    eval_slug = ''.join(ch if ch.isalnum() else '_' for ch in selected.lower())

    with st.container(key=f'eval_stage_{eval_slug}'):
        st.markdown(
            f'<div class="eval-kpi-grid">'
            f'<div class="eval-kpi"><small>Akurasi Uji</small><strong>{rec["accuracy"]:.2%}</strong></div>'
            f'<div class="eval-kpi"><small>Presisi Makro</small><strong>{rec["precision"]:.4f}</strong></div>'
            f'<div class="eval-kpi"><small>Recall Makro</small><strong>{rec["recall"]:.4f}</strong></div>'
            f'<div class="eval-kpi"><small>Macro F1</small><strong>{rec["f1"]:.4f}</strong></div>'
            f'</div>'
            f'<div class="eval-meta-strip">'
            f'<span><strong>{html.escape(selected)}</strong> &middot; {html.escape(rec["task"])}</span>'
            f'<span>Dataset: {html.escape(rec["dataset"])} &middot; {rec["test_n"]:,} sampel uji</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    show_detail = st.toggle(
        f'Tampilkan matriks kebingungan, kurva, & arsitektur {selected}',
        key='overview_eval_detail_toggle',
        value=False,
        on_change=lambda: st.session_state.__setitem__('skip_hero_anim', True),
    )
    if show_detail:
        with st.container(key=f'detail_reveal_overview_{eval_slug}'):
            c_cm, c_info = st.columns([1.15, 1], gap='large', vertical_alignment='top')
            with c_cm:
                st.markdown(confusion_matrix_html(selected), unsafe_allow_html=True)
            with c_info:
                st.markdown(
                    f'<div class="eval-summary-panel">'
                    f'<div class="section-index-tag" style="margin-bottom:6px">SUMBER HISTORIS NOTEBOOK</div>'
                    f'<p class="eval-model-desc">{html.escape(rec["note"])}</p>'
                    f'<p class="eval-arch-note">{html.escape(rec.get("arch_summary", ""))}</p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                curves = training_curves_html(selected)
                if curves:
                    st.markdown(curves, unsafe_allow_html=True)
