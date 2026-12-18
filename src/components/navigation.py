import html
import streamlit as st
from components.icons import ARROW_UP_SVG

MENU_ITEMS = [
    ('01', 'Beranda', 'Ringkasan & daftar model', 'Overview'),
    ('02', 'Klasifikasi gambar', 'ResNet101', 'Image'),
    ('03', 'Analisis sentimen', 'BERT', 'Text'),
    ('04', 'Data tabular', 'TabNet TL & Scratch', 'Tabular'),
    ('05', 'Pengenalan angka', 'Logistic Regression · Tambahan', 'Extra'),
]

PAGE_LABELS = {
    'Overview': 'Beranda',
    'Image': 'Klasifikasi gambar',
    'Text': 'Analisis sentimen',
    'Tabular': 'Data tabular',
    'Extra': 'Pengenalan angka',
}


def navigate_to(page_key: str) -> None:
    prev = st.session_state.get('nav_page', 'Overview')
    st.session_state['nav_page'] = page_key
    if page_key != prev:
        st.session_state['nav_seq'] = st.session_state.get('nav_seq', 0) + 1


def render_floating_navigation(active_page: str) -> None:
    with st.container(key='ml_top_nav'):
        col_left, col_mid, col_right = st.columns([1.4, 2.2, 1.4], vertical_alignment='center')
        with col_left:
            st.button(
                'ML STUDIO',
                key='nav_brand_btn',
                on_click=navigate_to,
                args=('Overview',),
            )
        with col_mid:
            if active_page == 'Overview':
                st.markdown(
                    '<nav class="nav-center-links" aria-label="Navigasi bagian beranda">'
                    '<a href="#top-anchor" class="nav-link active">Beranda</a>'
                    '<a href="#model-directory" class="nav-link">Model</a>'
                    '<a href="#evaluation-section" class="nav-link">Evaluasi</a>'
                    '</nav>',
                    unsafe_allow_html=True,
                )
            else:
                current_label = PAGE_LABELS.get(active_page, active_page)
                with st.container(key='nav_sub_links'):
                    c_h, c_sep = st.columns([1, 1.8], vertical_alignment='center')
                    with c_h:
                        st.button(
                            'Beranda',
                            key='nav_home_btn',
                            type='secondary',
                            on_click=navigate_to,
                            args=('Overview',),
                        )
                    with c_sep:
                        st.markdown(
                            f'<div class="nav-crumb" aria-current="page">'
                            f'<span class="crumb-sep" aria-hidden="true">/</span>'
                            f'<span>{html.escape(current_label)}</span>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
        with col_right:
            # Key scoped by active_page so popover closes automatically after page change
            with st.container(key=f'nav_pop_{active_page}'):
                with st.container(key='nav_menu_popover'):
                    with st.popover('Menu'):
                        st.markdown(
                            '<div class="pop-head">NAVIGASI HALAMAN</div>',
                            unsafe_allow_html=True,
                        )
                        with st.container(key='nav_pop_items'):
                            for idx, (num, title, sub, page_key) in enumerate(MENU_ITEMS):
                                is_current = active_page == page_key
                                st.button(
                                    f'{num} · {title}',
                                    key=f'menu_item_{idx}_{active_page}',
                                    type='primary' if is_current else 'secondary',
                                    on_click=navigate_to,
                                    args=(page_key,),
                                    width='stretch',
                                )


def render_footer() -> None:
    st.markdown(
        f'<footer class="studio-footer">'
        f'<div class="footer-brand">'
        f'<strong>ML Studio</strong>'
        f'<span>Praktikum Machine Learning — Modul 06 &nbsp;&middot;&nbsp; Informatika UMM</span>'
        f'</div>'
        f'<a href="#top-anchor" class="back-to-top">Kembali ke atas {ARROW_UP_SVG}</a>'
        f'</footer>',
        unsafe_allow_html=True,
    )
