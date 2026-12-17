import html
import streamlit as st
from components.icons import load_svg
from components.navigation import navigate_to


def _status_badge(is_ready: bool) -> str:
    cls = 'ready' if is_ready else 'pending'
    txt = 'Ready' if is_ready else 'Model belum tersedia'
    return f'<span class="studio-status {cls}"><span class="s-dot"></span>{txt}</span>'


def render_model_directory(ready_map: dict[str, bool], extra_ready: bool, paper_uri: str) -> None:
    st.markdown(
        '<section class="studio-section" id="model-directory">'
        '<div class="section-head-split">'
        '<div>'
        '<span class="section-index-tag">01 / WORKSPACE DIRECTORY</span>'
        '<h2 class="section-title">Choose a model.</h2>'
        '<p class="section-sub">Select a model to start testing.</p>'
        '</div>'
        '</div>'
        '</section>',
        unsafe_allow_html=True,
    )

    items = [
        (
            '01',
            'Image Classification',
            'ResNet101',
            'Rock, paper, scissors.',
            load_svg('image_scan'),
            f'<div class="dir-preview-thumb"><img src="{paper_uri}" alt="Hand gesture sample"></div>',
            ready_map.get('image', False),
            'Image',
        ),
        (
            '02',
            'Text Classification',
            'BERT',
            'Product review sentiment.',
            load_svg('text_tokens'),
            '',
            ready_map.get('text', False),
            'Text',
        ),
        (
            '03',
            'Tabular Classification',
            'TabNet',
            'Income classification.',
            load_svg('tabular_grid'),
            '',
            ready_map.get('tabular', False),
            'Tabular',
        ),
    ]

    for num, category, model_name, desc, icon_svg, thumb_html, is_ok, target_page in items:
        with st.container(key=f'dir_row_{num}'):
            c_row, c_action = st.columns([5.6, 1], vertical_alignment='center')
            with c_row:
                st.markdown(
                    f'<div class="dir-item-inner">'
                    f'<span class="dir-num">{html.escape(num)}</span>'
                    f'<div class="dir-icon">{icon_svg}</div>'
                    f'<div>'
                    f'<div class="dir-name">{html.escape(model_name)}</div>'
                    f'<div class="dir-task">{html.escape(category)}</div>'
                    f'</div>'
                    f'<div class="dir-desc-col">{thumb_html}<span class="dir-summary">{html.escape(desc)}</span></div>'
                    f'<div>{_status_badge(is_ok)}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with c_action:
                with st.container(key=f'dir_open_{num}'):
                    st.button(
                        'Open  ↗',
                        key=f'btn_dir_open_{num}',
                        on_click=navigate_to,
                        args=(target_page,),
                        width='stretch',
                    )

    # Unified Extra Experiment strip underneath
    with st.container(key='extra_strip_row'):
        e_left, e_right = st.columns([5.6, 1], vertical_alignment='center')
        with e_left:
            digit_icon = load_svg('digit_matrix')
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap">'
                f'<div style="display:flex;align-items:center;gap:16px">'
                f'<div class="dir-icon" style="width:44px;height:44px">{digit_icon}</div>'
                f'<div>'
                f'<div style="font-family:var(--font-display);font-weight:700;font-size:18px;color:var(--text)">'
                f'Extra Experiment &mdash; Logistic Regression</div>'
                f'<div style="font-size:13.5px;color:var(--text-secondary)">'
                f'Handwritten digits (8 &times; 8) &middot; Flask integration</div>'
                f'</div>'
                f'</div>'
                f'{_status_badge(extra_ready)}'
                f'</div>',
                unsafe_allow_html=True,
            )
        with e_right:
            st.button(
                'Open  ↗',
                key='btn_dir_open_extra',
                on_click=navigate_to,
                args=('Extra',),
                width='stretch',
            )
