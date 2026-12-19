import streamlit as st
from components.icons import ARROW_DOWN_SVG, sample_data_uri


def render_hero() -> None:
    skip_anim = st.session_state.pop('skip_hero_anim', False)
    anim_cls = 'hero-settled' if skip_anim else 'hero-animate-once'

    rock_uri = sample_data_uri('rock.png')
    paper_uri = sample_data_uri('paper.png')
    scissors_uri = sample_data_uri('scissors.png')

    thumbs_html = ''
    if rock_uri and paper_uri and scissors_uri:
        thumbs_html = (
            '<div class="hv-gesture-row">'
            f'<div class="hv-thumb"><img src="{rock_uri}" alt="" aria-hidden="true"><span>Batu</span></div>'
            f'<div class="hv-thumb"><img src="{paper_uri}" alt="" aria-hidden="true"><span>Kertas</span></div>'
            f'<div class="hv-thumb"><img src="{scissors_uri}" alt="" aria-hidden="true"><span>Gunting</span></div>'
            '</div>'
        )

    # Identia-inspired seamless Voronoi fracture lines across full hero canvas
    voronoi_svg = (
        '<svg class="hv-voronoi-lines" viewBox="0 0 1280 460" preserveAspectRatio="none" '
        'fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true" focusable="false">'
        '<g stroke="#FFFFFF" stroke-width="2.4" stroke-opacity="0.86">'
        '<path d="M598 0 L664 196 L516 460"/>'
        '<path d="M664 196 L962 152 L1280 248"/>'
        '<path d="M962 152 L1068 0"/>'
        '<path d="M846 318 L992 460"/>'
        '<path d="M664 196 L846 318 L1280 248"/>'
        '</g>'
        '</svg>'
    )

    with st.container(key='hero_section_wrap'):
        st.markdown(
            f'<section class="hero-voronoi-stage {anim_cls}" aria-label="Pengantar ML Studio">'
            f'{voronoi_svg}'
            f'<div class="hv-grid">'
            # Left Editorial Column
            f'<div class="hero-copy {anim_cls}">'
            f'<div class="chamfer-tag-wrap">'
            f'<span class="chamfer-tag"><span class="ct-dot" aria-hidden="true"></span>ML STUDIO &middot; MODUL 06</span>'
            f'</div>'
            f'<h1 class="hero-headline">'
            f'<span class="hl-mask"><span class="hl-dark">Uji model.</span></span>'
            f'<span class="hl-mask"><span class="hl-gray">Lihat prediksinya.</span></span>'
            f'</h1>'
            f'<p class="hero-sub">'
            f'Satu ruang kerja untuk menguji model citra, sentimen teks, data tabular, dan angka tulisan tangan.'
            f'</p>'
            f'<div class="hero-cta-row">'
            f'<a href="#model-directory" class="cta-btn primary-ink">'
            f'<span>Pilih model</span>'
            f'<span class="cta-arrow" aria-hidden="true">{ARROW_DOWN_SVG}</span>'
            f'</a>'
            f'<a href="#evaluation-section" class="cta-btn secondary">Lihat evaluasi</a>'
            f'</div>'
            f'</div>'
            # Right Real-Asset Architectural Collage Column (Identia Voronoi + Copy Haste real UI previews)
            f'<div class="hv-visual-col {anim_cls}" aria-hidden="true">'
            f'<div class="hv-float-tag t1">RESNET101 &middot; 224&times;224</div>'
            f'<div class="hv-float-tag t2">BERT &middot; WORDPIECE</div>'
            f'<div class="hv-preview-stack">'
            f'<div class="hv-card hv-card-img">'
            f'<div class="hv-card-bar"><span class="hv-dot blue"></span><span>SAMPEL CITRA ASLI</span><span class="hv-mono-r">3 KELAS</span></div>'
            f'{thumbs_html}'
            f'</div>'
            f'<div class="hv-card-split">'
            f'<div class="hv-card hv-card-tok">'
            f'<div class="hv-card-bar"><span class="hv-dot dark"></span><span>TOKEN BERT</span></div>'
            f'<div class="hv-tok-row">'
            f'<span class="hv-tok spec">[CLS]</span>'
            f'<span class="hv-tok">great</span>'
            f'<span class="hv-tok">quality</span>'
            f'<span class="hv-tok spec">[SEP]</span>'
            f'</div>'
            f'</div>'
            f'<div class="hv-card hv-card-tab">'
            f'<div class="hv-card-bar"><span class="hv-dot blue"></span><span>TABNET &times;2</span></div>'
            f'<div class="hv-tab-bars">'
            f'<div class="hv-tb"><span>TL</span><i><b style="width:82%"></b></i></div>'
            f'<div class="hv-tb"><span>SC</span><i><b class="dark" style="width:78%"></b></i></div>'
            f'</div>'
            f'</div>'
            f'</div>'
            f'</div>'
            f'</div>'
            f'</div>'
            f'</section>',
            unsafe_allow_html=True,
        )
