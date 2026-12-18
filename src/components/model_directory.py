import html
import streamlit as st
from components.icons import hex_model_icon_svg
from components.navigation import navigate_to


def _status_indicator(is_ready: bool, ready_label: str = 'Artefak siap', pending_label: str = 'Belum lengkap') -> str:
    cls = 'ready' if is_ready else 'pending'
    txt = ready_label if is_ready else pending_label
    return f'<span class="status-inline {cls}"><span class="s-dot" aria-hidden="true"></span>{html.escape(txt)}</span>'


def render_model_directory(ready_map: dict[str, bool], extra_ready: bool) -> None:
    st.markdown(
        '<section class="studio-section dir-section-head" id="model-directory" aria-labelledby="dir-heading">'
        '<div class="dir-head-row">'
        '<div>'
        '<span class="section-index-tag">01 / DIREKTORI MODEL</span>'
        '<h2 id="dir-heading" class="section-title">Pilih model. <span class="muted">Langsung uji dengan contoh atau data baru.</span></h2>'
        '</div>'
        '</div>'
        '</section>',
        unsafe_allow_html=True,
    )

    items = [
        (
            '01',
            'image',
            'Klasifikasi gambar',
            'ResNet101',
            'Kenali gestur batu, kertas, atau gunting.',
            ready_map.get('image', False),
            'Artefak siap',
            'File belum lengkap',
            'Image',
            False,
        ),
        (
            '02',
            'text',
            'Analisis sentimen',
            'BERT',
            'Uji sentimen ulasan berbahasa Inggris.',
            ready_map.get('text', False),
            'Artefak siap',
            'File belum lengkap',
            'Text',
            False,
        ),
        (
            '03',
            'tabular',
            'Data tabular',
            'TabNet',
            'Bandingkan dua model pada data yang sama.',
            ready_map.get('tabular', False),
            'Artefak siap',
            'File belum lengkap',
            'Tabular',
            False,
        ),
        (
            '04',
            'digits',
            'Pengenalan angka',
            'Logistic Regression',
            'Kenali angka tulisan tangan pada kisi 8 × 8.',
            extra_ready,
            'Model siap',
            'Belum tersedia',
            'Extra',
            True,
        ),
    ]

    with st.container(key='dir_list_shell'):
        for num, icon_kind, task_name, model_name, desc, is_ok, ok_txt, pend_txt, target_page, is_extra in items:
            extra_tag = '<span class="dir-extra-tag">Tambahan</span>' if is_extra else ''
            with st.container(key=f'dir_row_{num}'):
                c_info, c_action = st.columns([5.3, 1.05], vertical_alignment='center')
                with c_info:
                    st.markdown(
                        f'<div class="dir-item-inner">'
                        f'<div class="dir-identity">'
                        f'<span class="dir-index" aria-hidden="true">{html.escape(num)}</span>'
                        f'<div class="dir-hex-icon">{hex_model_icon_svg(icon_kind)}</div>'
                        f'<div class="dir-titles">'
                        f'<div class="dir-task-title">{html.escape(task_name)}{extra_tag}</div>'
                        f'<div class="dir-arch-sub">{html.escape(model_name)}</div>'
                        f'</div>'
                        f'</div>'
                        f'<p class="dir-summary">{html.escape(desc)}</p>'
                        f'<div class="dir-status-cell">{_status_indicator(is_ok, ok_txt, pend_txt)}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                with c_action:
                    with st.container(key=f'dir_open_{num}'):
                        st.button(
                            f'Buka `{task_name}`',
                            key=f'btn_dir_open_{num}',
                            on_click=navigate_to,
                            args=(target_page,),
                            width='stretch',
                        )
