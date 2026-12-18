import streamlit as st
from components.icons import ARROW_DOWN_SVG, hero_flow_svg


def render_hero() -> None:
    skip_anim = st.session_state.pop('skip_hero_anim', False)
    anim_cls = 'hero-settled' if skip_anim else 'hero-animate-once'

    with st.container(key='hero_section_wrap'):
        col_copy, col_vis = st.columns([7, 5], gap='large', vertical_alignment='center')

        with col_copy:
            st.markdown(
                f'<section class="hero-copy {anim_cls}" aria-label="Pengantar ML Studio">'
                f'<div class="studio-eyebrow">'
                f'<span class="eyebrow-rule" aria-hidden="true"></span>'
                f'<span>ML STUDIO / MODUL 06</span>'
                f'</div>'
                f'<h1 class="hero-headline">'
                f'<span class="hl-mask"><span class="hl-dark">Uji model.</span></span>'
                f'<span class="hl-mask"><span class="hl-gray">Lihat prediksinya.</span></span>'
                f'</h1>'
                f'<p class="hero-sub">'
                f'Pilih gambar, ulasan, atau data tabular untuk mencoba model.'
                f'</p>'
                f'<div class="hero-cta-row">'
                f'<a href="#model-directory" class="cta-btn primary">'
                f'<span>Pilih model</span>'
                f'<span class="cta-arrow" aria-hidden="true">{ARROW_DOWN_SVG}</span>'
                f'</a>'
                f'<a href="#evaluation-section" class="cta-btn secondary">Lihat evaluasi</a>'
                f'</div>'
                f'</section>',
                unsafe_allow_html=True,
            )

        with col_vis:
            st.markdown(
                f'<div class="hero-visual-stage {anim_cls}" tabindex="0" aria-label="Ilustrasi alur inferensi ML Studio">'
                f'{hero_flow_svg()}'
                f'</div>',
                unsafe_allow_html=True,
            )
