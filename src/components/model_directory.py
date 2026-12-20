import html
import streamlit as st
from components.icons import terracotta_svg_uri
from components.navigation import navigate_to


def _status_badge(is_ready: bool, ready_label: str, pending_label: str) -> str:
    cls = 'ready' if is_ready else 'pending'
    txt = ready_label if is_ready else pending_label
    return (
        f'<span class="dir-status-pill {cls}">'
        f'<span class="s-dot" aria-hidden="true"></span>'
        f'{html.escape(txt)}'
        f'</span>'
    )


def render_model_directory(ready_map: dict[str, bool], extra_ready: bool) -> None:
    items = [
        {
            'num': '01',
            'svg_idx': 0,
            'task': 'Citra',
            'model': 'ResNet101',
            'kind_tag': 'Eksperimen utama',
            'desc': 'Unggah foto gestur batu, kertas, atau gunting untuk klasifikasi tiga kelas.',
            'note': 'Input RGB 224 × 224 bilinear melalui subproses TensorFlow terisolasi.',
            'ready': ready_map.get('image', False),
            'ready_lbl': 'Artefak siap',
            'pending_lbl': 'Artefak belum lengkap',
            'page': 'Image',
        },
        {
            'num': '02',
            'svg_idx': 1,
            'task': 'Sentimen teks',
            'model': 'BERT',
            'kind_tag': 'Eksperimen utama',
            'desc': 'Ketik ulasan produk berbahasa Inggris untuk melihat probabilitas tiga sentimen.',
            'note': 'Tokenizer WordPiece asli hingga 128 token dengan softmax tiga kelas.',
            'ready': ready_map.get('text', False),
            'ready_lbl': 'Artefak siap',
            'pending_lbl': 'Artefak belum lengkap',
            'page': 'Text',
        },
        {
            'num': '03',
            'svg_idx': 2,
            'task': 'Data tabular',
            'model': 'TabNet',
            'kind_tag': 'Eksperimen utama',
            'desc': 'Gunakan satu profil simulasi untuk membandingkan transfer learning dan scratch.',
            'note': 'Dua model diuji pada record identik memakai imputer, encoder, dan scaler latih.',
            'ready': ready_map.get('tabular', False),
            'ready_lbl': 'Artefak siap',
            'pending_lbl': 'Artefak belum lengkap',
            'page': 'Tabular',
        },
        {
            'num': '04',
            'svg_idx': 3,
            'task': 'Angka tulisan tangan',
            'model': 'Logistic Regression',
            'kind_tag': 'Eksperimen tambahan',
            'desc': 'Eksperimen tambahan dengan kisi piksel 8 × 8 untuk sepuluh kelas angka 0–9.',
            'note': 'Melayani melalui server Flask bila aktif atau fallback lokal digits_model.joblib.',
            'ready': extra_ready,
            'ready_lbl': 'Model siap',
            'pending_lbl': 'Belum tersedia',
            'page': 'Extra',
        },
    ]

    with st.container(key='dir_dark_band'):
        st.markdown(
            '<section class="tc-dark-head" id="model-directory" aria-labelledby="dir-heading">'
            '<div class="tc-dark-kicker">01 &mdash; 04 &nbsp;/&nbsp; DIREKTORI MODEL</div>'
            '<h2 id="dir-heading" class="tc-dark-title">'
            'Apa yang ingin <mark class="apricot-mark">kamu uji?</mark>'
            '</h2>'
            '</section>',
            unsafe_allow_html=True,
        )

        col_list, col_preview = st.columns([55, 45], gap='large', vertical_alignment='top')

        with col_list:
            with st.container(key='dir_list_shell'):
                for it in items:
                    num = it['num']
                    icon_uri = terracotta_svg_uri(it['svg_idx'])
                    is_extra = it['page'] == 'Extra'
                    kind_cls = 'extra' if is_extra else 'core'
                    with st.container(key=f'dir_row_{num}'):
                        c_meta, c_btn = st.columns([4.8, 1.3], vertical_alignment='center')
                        with c_meta:
                            st.markdown(
                                f'<div class="tc-row-inner">'
                                f'<span class="tc-row-num" aria-hidden="true">{html.escape(num)}</span>'
                                f'<img class="tc-row-icon" src="{icon_uri}" width="44" height="44" alt="" aria-hidden="true">'
                                f'<div class="tc-row-copy">'
                                f'<div class="tc-row-head">'
                                f'<span class="tc-row-task">{html.escape(it["task"])}</span>'
                                f'<span class="tc-row-kind {kind_cls}">{html.escape(it["kind_tag"])}</span>'
                                f'</div>'
                                f'<div class="tc-row-model">{html.escape(it["model"])}</div>'
                                f'<p class="tc-row-desc">{html.escape(it["desc"])}</p>'
                                f'</div>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
                        with c_btn:
                            with st.container(key=f'dir_open_{num}'):
                                st.button(
                                    f'Buka `{it["task"]}`',
                                    key=f'btn_dir_open_{num}',
                                    on_click=navigate_to,
                                    args=(it['page'],),
                                    width='stretch',
                                )

        with col_preview:
            slides = []
            for it in items:
                icon_uri = terracotta_svg_uri(it['svg_idx'])
                status_html = _status_badge(it['ready'], it['ready_lbl'], it['pending_lbl'])
                slides.append(
                    f'<article class="tc-preview-slide slide-{it["num"]}" aria-label="Ringkasan {html.escape(it["task"])}">'
                    f'<div class="tc-prev-top">'
                    f'<span class="tc-prev-type">{html.escape(it["num"])} &middot; {html.escape(it["task"])}</span>'
                    f'{status_html}'
                    f'</div>'
                    f'<div class="tc-prev-art">'
                    f'<img src="{icon_uri}" width="116" height="116" alt="" aria-hidden="true">'
                    f'</div>'
                    f'<div class="tc-prev-kind">{html.escape(it["kind_tag"])}</div>'
                    f'<h3 class="tc-prev-name">{html.escape(it["model"])}</h3>'
                    f'<p class="tc-prev-desc">{html.escape(it["desc"])}</p>'
                    f'<div class="tc-prev-note">{html.escape(it["note"])}</div>'
                    f'<div class="tc-prev-hint">Klik baris di kiri untuk langsung membuka ruang kerja &rarr;</div>'
                    f'</article>'
                )
            st.markdown(
                '<div class="tc-preview-sticky">'
                '<div class="tc-preview-stage">'
                + ''.join(slides)
                + '</div>'
                '</div>',
                unsafe_allow_html=True,
            )
