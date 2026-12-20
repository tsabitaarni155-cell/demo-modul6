import html
import streamlit as st
from components.icons import ARROW_UP_SVG

MENU_ITEMS = [
    ('01', 'Beranda', 'Ringkasan & daftar model', 'Overview'),
    ('02', 'Citra · ResNet101', 'Batu, kertas, gunting', 'Image'),
    ('03', 'Sentimen teks · BERT', 'Ulasan bahasa Inggris', 'Text'),
    ('04', 'Data tabular · TabNet', 'Transfer learning & scratch', 'Tabular'),
    ('05', 'Digits · Tambahan', 'Logistic Regression 8 × 8', 'Extra'),
]

PAGE_LABELS = {
    'Overview': 'Beranda',
    'Image': 'Citra · ResNet101',
    'Text': 'Sentimen teks · BERT',
    'Tabular': 'Data tabular · TabNet',
    'Extra': 'Digits · Tambahan',
}


def navigate_to(page_key: str) -> None:
    prev = st.session_state.get('nav_page', 'Overview')
    st.session_state['nav_page'] = page_key
    if page_key != prev:
        st.session_state['nav_seq'] = st.session_state.get('nav_seq', 0) + 1


def render_floating_navigation(active_page: str) -> None:
    with st.container(key='ml_top_nav'):
        col_left, col_mid, col_right = st.columns([1.35, 2.3, 1.35], vertical_alignment='center')
        with col_left:
            st.button(
                'ML Studio',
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
                    c_h, c_sep = st.columns([1, 2.2], vertical_alignment='center')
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
                            '<div class="pop-head">AKSES CEPAT EKSPERIMEN</div>',
                            unsafe_allow_html=True,
                        )
                        with st.container(key='nav_pop_items'):
                            for idx, (num, title, _sub, page_key) in enumerate(MENU_ITEMS):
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
        '<div class="studio-footer-shell">'
        '<div class="studio-footer-meta">'
        '<div class="sf-brand">ML Studio <span class="sf-sep">/</span> Lab Assignment Modul 06</div>'
        '<div class="sf-sub">Informatika Universitas Muhammadiyah Malang &middot; Inferensi aktual terpisah dari evaluasi historis</div>'
        '</div>'
        f'<a class="top-link" href="#top-anchor">Kembali ke atas {ARROW_UP_SVG}</a>'
        '</div>',
        unsafe_allow_html=True,
    )
