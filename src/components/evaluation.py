import html
from pathlib import Path
import streamlit as st
from components.charts import confusion_matrix_html, evaluation_table_html, training_curves_html


def _select_eval_model(name: str) -> None:
    st.session_state['studio_eval_selected'] = name
    st.session_state['skip_hero_anim'] = True


def render_evaluation_section(model_eval: dict, root_dir: Path) -> None:
    _ = root_dir
    st.markdown(
        '<section class="studio-section" id="evaluation-section" aria-labelledby="eval-heading">'
        '<div class="section-head-split">'
        '<div>'
        '<span class="section-index-tag">02 &nbsp;/&nbsp; EVALUASI HISTORIS</span>'
        '<h2 id="eval-heading" class="section-title">Baca hasil tiap eksperimen.</h2>'
        '<p class="section-sub">'
        'Metrik uji historis dari notebook Modul 5 dan <code>extra/metrics.json</code>, '
        'terpisah dari prediksi langsung. Jangan membandingkan akurasi antar eksperimen dengan dataset berbeda.'
        '</p>'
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
    source_tag = 'extra/metrics.json (held-out test Digits)' if selected == 'Digits (Ekstra)' else 'Notebook evaluasi Modul 5'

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
            f'<span>Dataset: {html.escape(rec["dataset"])} &middot; {rec["test_n"]:,} sampel uji &middot; {html.escape(source_tag)}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    if selected in ('TabNet TL', 'TabNet Scratch') and 'TabNet TL' in model_eval and 'TabNet Scratch' in model_eval:
        tl = model_eval['TabNet TL']
        sc = model_eval['TabNet Scratch']
        st.markdown(
            '<div class="same-split-compare">'
            '<span class="ssc-label">Perbandingan pada dataset &amp; split identik (6.586 sampel uji Adult Income)</span>'
            f'<span class="ssc-vals">'
            f'TabNet TL: Akurasi <strong>{tl["accuracy"]:.2%}</strong> (Macro F1 {tl["f1"]:.4f}) &nbsp;&middot;&nbsp; '
            f'TabNet Scratch: Akurasi <strong>{sc["accuracy"]:.2%}</strong> (Macro F1 {sc["f1"]:.4f})'
            f'</span>'
            '</div>',
            unsafe_allow_html=True,
        )

    show_detail = st.toggle(
        f'Tampilkan matriks kebingungan, kurva, & tabel data {selected}',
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
                    f'<div class="section-index-tag" style="margin-bottom:6px">{html.escape(source_tag.upper())}</div>'
                    f'<p class="eval-model-desc">{html.escape(rec["note"])}</p>'
                    f'<p class="eval-arch-note">{html.escape(rec.get("arch_summary", ""))}</p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                curves = training_curves_html(selected)
                if curves:
                    st.markdown(curves, unsafe_allow_html=True)
            st.markdown(evaluation_table_html(selected), unsafe_allow_html=True)
