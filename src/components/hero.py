from pathlib import Path
import streamlit as st
import streamlit.components.v1 as components
from components.icons import ARROW_RIGHT_SVG

ASSETS_DIR = Path(__file__).resolve().parents[1] / 'assets'


def _particles_html() -> str:
    return (ASSETS_DIR / 'particles.html').read_text(encoding='utf-8')


def render_hero() -> None:
    col_copy, col_vis = st.columns([0.96, 1.04], gap='large', vertical_alignment='center')

    with col_copy:
        st.markdown(
            f'<div class="studio-eyebrow">'
            f'<span class="live-dot"></span>'
            f'<span>PRAKTIKUM MACHINE LEARNING / MODUL 06</span>'
            f'<span class="sep">&middot;</span>'
            f'<span>Informatika UMM</span>'
            f'</div>'
            f'<h1 class="hero-headline">'
            f'<span class="line-mask"><span class="hl-dark">Eksplorasi model cerdas.</span></span>'
            f'<span class="line-mask"><span class="hl-gray">Uji cara mesin berpikir.</span></span>'
            f'</h1>'
            f'<p class="hero-sub">'
            f'Uji model klasifikasi citra, sentimen teks, dan data tabular secara langsung dalam satu ruang kerja interaktif.'
            f'</p>'
            f'<div class="hero-cta-row">'
            f'<a href="#model-directory" class="capsule-cta primary">'
            f'<span>Jelajahi Model</span>'
            f'<span class="capsule-circle">{ARROW_RIGHT_SVG}</span>'
            f'</a>'
            f'<a href="#evaluation-section" class="capsule-cta secondary">'
            f'<span>Lihat Evaluasi</span>'
            f'<span class="capsule-circle">{ARROW_RIGHT_SVG}</span>'
            f'</a>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with col_vis:
        if hasattr(st, 'iframe'):
            st.iframe(_particles_html(), height=384)
        else:
            components.html(_particles_html(), height=384, scrolling=False)

    st.markdown(
        '<div class="wordmark-wrap">'
        '<div class="studio-wordmark" aria-label="ML Studio">ML STUDIO</div>'
        '</div>',
        unsafe_allow_html=True,
    )
