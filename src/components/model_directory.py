import html
import streamlit as st
from components.icons import (
    blueprint_modality_svg,
    dark_orbital_graph_svg,
    hex_index_badge_svg,
    hex_model_icon_svg,
    sample_data_uri,
)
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
        '<div class="chamfer-tag-wrap"><span class="chamfer-tag">01 / DIREKTORI MODEL</span></div>'
        '<h2 id="dir-heading" class="section-title">Pilih model. <span class="muted">Langsung uji dengan contoh atau data baru.</span></h2>'
        '</div>'
        '</div>'
        '</section>',
        unsafe_allow_html=True,
    )

    items = [
        (
            '01',
            '1',
            'image',
            'Klasifikasi gambar',
            'ResNet101',
            'Kenali gestur batu, kertas, atau gunting.',
            ready_map.get('image', False),
            'Artefak siap',
            'File belum lengkap',
            'Image',
            False,
            'Citra 224×224 · 3 kelas',
        ),
        (
            '02',
            '2',
            'text',
            'Analisis sentimen',
            'BERT',
            'Uji sentimen ulasan berbahasa Inggris.',
            ready_map.get('text', False),
            'Artefak siap',
            'File belum lengkap',
            'Text',
            False,
            'WordPiece · maks. 128 token',
        ),
        (
            '03',
            '3',
            'tabular',
            'Data tabular',
            'TabNet',
            'Bandingkan dua model pada data yang sama.',
            ready_map.get('tabular', False),
            'Artefak siap',
            'File belum lengkap',
            'Tabular',
            False,
            'TL vs From Scratch · 12 fitur',
        ),
        (
            '04',
            '4',
            'digits',
            'Pengenalan angka',
            'Logistic Regression',
            'Kenali angka tulisan tangan pada kisi 8 × 8.',
            extra_ready,
            'Model siap',
            'Belum tersedia',
            'Extra',
            True,
            'Kisi 8×8 · Flask / lokal',
        ),
    ]

    with st.container(key='dir_list_shell'):
        for num, short_n, icon_kind, task_name, model_name, desc, is_ok, ok_txt, pend_txt, target_page, is_extra, _ in items:
            extra_tag = '<span class="dir-extra-tag">Tambahan</span>' if is_extra else ''
            with st.container(key=f'dir_row_{num}'):
                c_info, c_action = st.columns([5.3, 1.05], vertical_alignment='center')
                with c_info:
                    st.markdown(
                        f'<div class="dir-item-inner">'
                        f'<div class="dir-identity">'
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

    # High-contrast dark-ink architectural showcase (Identia 'Three capabilities' + '5 Linked Attributes' + Copy Haste previews)
    r_uri = sample_data_uri('rock.png')
    p_uri = sample_data_uri('paper.png')
    s_uri = sample_data_uri('scissors.png')
    mini_gestures = ''
    if r_uri and p_uri and s_uri:
        mini_gestures = (
            f'<div class="dk-img-strip">'
            f'<img src="{r_uri}" alt="" aria-hidden="true">'
            f'<img src="{p_uri}" alt="" aria-hidden="true">'
            f'<img src="{s_uri}" alt="" aria-hidden="true">'
            f'</div>'
        )

    st.markdown(
        '<section class="dark-showcase-band" aria-labelledby="showcase-heading">'
        '<div class="dk-head">'
        '<div class="dk-kicker-pill">ARSITEKTUR RUANG KERJA</div>'
        '<h2 id="showcase-heading" class="dk-title">'
        'Empat modalitas. Satu ruang kerja.'
        '<span class="dk-muted">Terisolasi penuh untuk inferensi lokal dan cloud.</span>'
        '</h2>'
        '</div>'
        f'<div class="dk-orbital-wrap">{dark_orbital_graph_svg()}</div>'
        '<div class="dk-cap-grid">'
        # Card 1: ResNet101 real gesture preview
        '<article class="dk-cap-card">'
        '<div class="dk-cap-stage s-vision" aria-hidden="true">'
        '<div class="dk-win">'
        '<div class="dk-win-top"><span class="dk-w-dot"></span><span>RESNET101 · 224×224</span></div>'
        f'{mini_gestures}'
        '<div class="dk-win-foot"><span>TF Subprocess</span><span>RGB Bilinear</span></div>'
        '</div>'
        '</div>'
        '<h3>Klasifikasi Citra</h3>'
        '<p>Inferensi ResNet101 berjalan pada proses TensorFlow terisolasi agar stabil berdampingan dengan PyTorch.</p>'
        '</article>'
        # Card 2: BERT WordPiece token preview
        '<article class="dk-cap-card">'
        '<div class="dk-cap-stage s-nlp" aria-hidden="true">'
        '<div class="dk-win dk-win-dark">'
        '<div class="dk-win-top"><span class="dk-w-dot blue"></span><span>BERT · WORDPIECE</span></div>'
        '<div class="dk-quote">&ldquo;The quality is excellent...&rdquo;</div>'
        '<div class="dk-tok-list">'
        '<span class="dk-t sp">[CLS]</span><span class="dk-t">quality</span>'
        '<span class="dk-t hi">excellent</span><span class="dk-t sp">[SEP]</span>'
        '</div>'
        '</div>'
        '</div>'
        '<h3>Analisis Sentimen</h3>'
        '<p>Tokenizer WordPiece asli memetakan ulasan berbahasa Inggris ke probabilitas negatif, netral, dan positif.</p>'
        '</article>'
        # Card 3: TabNet TL vs Scratch comparison preview
        '<article class="dk-cap-card">'
        '<div class="dk-cap-stage s-tab" aria-hidden="true">'
        '<div class="dk-win">'
        '<div class="dk-win-top"><span class="dk-w-dot blue"></span><span>TABNET · 12 FITUR</span></div>'
        '<div class="dk-comp-row"><span>Transfer Learning</span><i><b class="b-blue" style="width:84%"></b></i></div>'
        '<div class="dk-comp-row"><span>From Scratch</span><i><b class="b-ink" style="width:76%"></b></i></div>'
        '<div class="dk-win-foot"><span>Preprocessor Asli</span><span>Tanpa Refit</span></div>'
        '</div>'
        '</div>'
        '<h3>Komparasi Tabular</h3>'
        '<p>Satu baris input diuji bersamaan oleh TabNet Transfer Learning dan From Scratch memakai preprocessor latih asli.</p>'
        '</article>'
        '</div>'
        '</section>',
        unsafe_allow_html=True,
    )

    # Identia 'Who we serve' inspired 4-column minimalist architectural blueprint strip
    bp_cells = []
    for num, short_n, icon_kind, task_name, model_name, _, _, _, _, _, _, spec_line in items:
        bp_cells.append(
            f'<div class="bp-col" tabindex="0">'
            f'<div class="bp-graphic">{blueprint_modality_svg(icon_kind)}</div>'
            f'<div class="bp-foot">'
            f'{hex_index_badge_svg(short_n)}'
            f'<div class="bp-labels">'
            f'<span class="bp-title">{html.escape(model_name)}</span>'
            f'<span class="bp-spec">{html.escape(spec_line)}</span>'
            f'</div>'
            f'</div>'
            f'</div>'
        )
    st.markdown(
        '<section class="bp-strip-section" aria-label="Ringkasan arsitektur empat modalitas">'
        '<div class="bp-strip-head">'
        '<span class="bp-strip-kicker">ARSITEKTUR MODALITAS</span>'
        '<span class="bp-strip-note">Inferensi nyata lokal · isolasi proses TensorFlow &amp; PyTorch</span>'
        '</div>'
        f'<div class="bp-strip-grid">{"".join(bp_cells)}</div>'
        '</section>',
        unsafe_allow_html=True,
    )
