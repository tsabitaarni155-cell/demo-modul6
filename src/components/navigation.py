import streamlit as st
from components.icons import ARROW_UP_SVG

MENU_ITEMS = [
    ('01', 'Ringkasan Utama', 'Overview'),
    ('02', 'Klasifikasi Citra', 'Image'),
    ('03', 'Klasifikasi Teks', 'Text'),
    ('04', 'Klasifikasi Tabular', 'Tabular'),
    ('05', 'Eksperimen Tambahan', 'Extra'),
]


def navigate_to(page_key: str) -> None:
    st.session_state['nav_page'] = page_key
    st.session_state['menu_open'] = False


def toggle_menu() -> None:
    st.session_state['menu_open'] = not st.session_state.get('menu_open', False)


def close_menu() -> None:
    st.session_state['menu_open'] = False


def directory_shortcut() -> None:
    if st.session_state.get('nav_page', 'Overview') != 'Overview':
        st.session_state['nav_page'] = 'Overview'
        st.session_state['menu_open'] = False
    else:
        st.session_state['menu_open'] = not st.session_state.get('menu_open', False)


def render_floating_navigation(active_page: str) -> None:
    if 'menu_open' not in st.session_state:
        st.session_state['menu_open'] = False

    menu_open = st.session_state['menu_open']
    st.markdown('<div id="top-anchor"></div>', unsafe_allow_html=True)

    with st.container(key='ml_floating_nav'):
        col_left, col_right = st.columns([1, 1])
        with col_left:
            st.button(
                'ML STUDIO',
                key='nav_brand_btn',
                on_click=navigate_to,
                args=('Overview',),
            )
        with col_right:
            with st.container(key='nav_right_wrap'):
                with st.container(key='nav_right_capsule'):
                    c_home, c_dir, c_menu = st.columns(3)
                    with c_home:
                        st.button(
                            'Beranda',
                            key='nav_home_btn',
                            type='primary' if active_page == 'Overview' else 'secondary',
                            on_click=navigate_to,
                            args=('Overview',),
                            help='Beranda Utama',
                        )
                    with c_dir:
                        st.button(
                            'Direktori',
                            key='nav_dir_btn',
                            type='primary' if active_page != 'Overview' else 'secondary',
                            on_click=directory_shortcut,
                            help='Direktori Model',
                        )
                    with c_menu:
                        st.button(
                            'Tutup' if menu_open else 'Menu',
                            key='nav_menu_toggle',
                            type='primary' if menu_open else 'secondary',
                            on_click=toggle_menu,
                        )

    if menu_open:
        with st.container(key='nav_menu_panel'):
            h_left, h_close = st.columns([4, 1], vertical_alignment='center')
            with h_left:
                st.markdown('<div class="menu-panel-head"><span>Navigasi Halaman</span></div>', unsafe_allow_html=True)
            with h_close:
                st.button('✕', key='nav_menu_close', on_click=close_menu, help='Tutup menu')
            st.markdown('<div style="height:1px;background:rgba(255,255,255,0.09);margin:6px 0 8px"></div>', unsafe_allow_html=True)

            for idx, (num, title, page_key) in enumerate(MENU_ITEMS):
                is_current = active_page == page_key
                st.button(
                    f'{num}   {title}',
                    key=f'menu_item_{idx}',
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
