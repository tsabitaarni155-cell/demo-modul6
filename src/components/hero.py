import streamlit as st
from components.icons import ARROW_DOWN_SVG, terracotta_hero_uri


def render_hero() -> None:
    skip_anim = st.session_state.pop('skip_hero_anim', False)
    anim_cls = 'hero-settled' if skip_anim else 'hero-animate-once'
    hero_uri = terracotta_hero_uri()
    photo_style = f' style="background-image:url(\'{hero_uri}\')"' if hero_uri else ''

    with st.container(key='hero_section_wrap'):
        st.markdown(
            f'<section class="tc-hero-stage {anim_cls}" aria-label="Pengantar ML Studio">'
            f'<div class="tc-hero-copy {anim_cls}">'
            f'<div class="tc-eyebrow">LAB ASSIGNMENT &nbsp;/&nbsp; 06</div>'
            f'<h1 class="hero-headline">'
            f'<span class="hl-mask"><span class="hl-line-1">Satu studio,</span></span>'
            f'<span class="hl-mask"><span class="hl-line-2"><em>empat eksperimen.</em></span></span>'
            f'</h1>'
            f'<p class="hero-sub">'
            f'Uji gambar, ulasan, data tabular,<br class="br-desktop"> atau angka tulisan tangan.'
            f'</p>'
            f'<div class="hero-cta-row">'
            f'<a href="#model-directory" class="cta-btn primary">'
            f'<span>Pilih model</span>'
            f'<span class="cta-arrow" aria-hidden="true">{ARROW_DOWN_SVG}</span>'
            f'</a>'
            f'<a href="#evaluation-section" class="cta-btn secondary">Lihat evaluasi</a>'
            f'</div>'
            f'</div>'
            f'<div class="tc-hero-photo {anim_cls}"{photo_style} aria-hidden="true"></div>'
            f'</section>',
            unsafe_allow_html=True,
        )
