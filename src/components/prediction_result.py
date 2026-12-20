import csv
import html
import io
import streamlit as st
from components.icons import load_svg, sentiment_svg, terracotta_svg_uri

EMPTY_ICON_INDEX = {
    'image_scan': 0,
    'text_tokens': 1,
    'tabular_grid': 2,
    'digit_matrix': 3,
}

CLASS_DISPLAY_ID = {
    'paper': 'Kertas (paper)',
    'rock': 'Batu (rock)',
    'scissors': 'Gunting (scissors)',
    'positive': 'Positif (positive)',
    'neutral': 'Netral (neutral)',
    'negative': 'Negatif (negative)',
}


def _display_label(raw_label: str) -> str:
    return CLASS_DISPLAY_ID.get(str(raw_label).lower(), str(raw_label))


def _ranked_csv(ranked: list[tuple[str, float]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(['kelas', 'probabilitas'])
    for raw_label, prob in ranked:
        writer.writerow([raw_label, prob])
    return buf.getvalue()


def render_empty_state(icon_name: str, title: str, subtitle: str) -> None:
    idx = EMPTY_ICON_INDEX.get(icon_name)
    uri = terracotta_svg_uri(idx) if idx is not None else ''
    if uri:
        icon_markup = f'<img src="{uri}" width="52" height="52" alt="" aria-hidden="true">'
    else:
        icon_markup = load_svg(icon_name).replace('#143DFF', '#993E28').replace('#143dff', '#993E28')
    st.markdown(
        f'<div class="studio-empty">'
        f'<div class="empty-icon" aria-hidden="true">{icon_markup}</div>'
        f'<strong>{html.escape(title)}</strong>'
        f'<p>{html.escape(subtitle)}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_probability_bars(
    items: list[tuple[str, float]],
    tone: str = 'clay',
    fixed_order: bool = False,
) -> None:
    ordered = items if fixed_order else sorted(items, key=lambda pair: pair[1], reverse=True)
    top_label = max(items, key=lambda pair: pair[1])[0] if items else ''
    rows = []
    for idx, (label, prob) in enumerate(ordered):
        pct = max(0.0, min(100.0, prob * 100.0))
        is_top = label == top_label
        if tone == 'charcoal':
            fill_cls = 'prob-fill charcoal' if is_top else 'prob-fill muted'
        else:
            fill_cls = 'prob-fill' if is_top else 'prob-fill muted'
        delay = idx * 45
        rows.append(
            f'<div class="prob-row">'
            f'<span class="prob-name">{html.escape(_display_label(label))}</span>'
            f'<div class="prob-track" role="progressbar" aria-valuenow="{pct:.1f}" aria-valuemin="0" aria-valuemax="100" '
            f'aria-label="{html.escape(_display_label(label))} {prob:.2%}">'
            f'<div class="{fill_cls}" style="width:{pct:.2f}%;animation-delay:{delay}ms"></div>'
            f'</div>'
            f'<span class="prob-pct">{prob:.2%}</span>'
            f'</div>'
        )
    st.markdown('<div class="prob-list">' + ''.join(rows) + '</div>', unsafe_allow_html=True)


def render_prediction_panel(
    values: dict[str, float],
    elapsed: float | None,
    dl_key: str,
    tone: str = 'default',
    sentiment_mode: bool = False,
    fixed_class_order: list[str] | None = None,
) -> None:
    ranked = sorted(values.items(), key=lambda pair: pair[1], reverse=True)
    top_label, top_prob = ranked[0]

    card_cls = 'pred-card'
    icon_html = ''
    if sentiment_mode:
        low = top_label.lower()
        if low in ('positive', 'negative', 'neutral'):
            card_cls += f' sentiment-{low}'
        icon_html = sentiment_svg(top_label)
    elif tone in ('blue', 'clay'):
        card_cls += ' accent-clay'
    elif tone == 'charcoal':
        card_cls += ' accent-charcoal'

    latency_html = f'<span>Durasi aktual: {elapsed * 1000:.1f} ms</span>' if elapsed is not None else ''
    st.markdown(
        f'<div class="pred-reveal" aria-live="polite">'
        f'<div class="{card_cls}">'
        f'<div class="pred-kicker">Hasil Prediksi Langsung</div>'
        f'<div class="pred-class-row">'
        f'<span class="pred-class-value">{icon_html}{html.escape(_display_label(top_label))}</span>'
        f'<span class="pred-conf-num">{top_prob:.2%}</span>'
        f'</div>'
        f'<div class="pred-meta-row">'
        f'<span>Probabilitas kelas tertinggi: {top_prob:.2%}</span>'
        f'{latency_html}'
        f'</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if fixed_class_order:
        items = [(k, values[k]) for k in fixed_class_order if k in values]
        render_probability_bars(items, tone=tone, fixed_order=True)
    else:
        render_probability_bars(ranked, tone=tone, fixed_order=False)

    st.download_button(
        'Unduh CSV',
        data=_ranked_csv(ranked),
        file_name=f'{dl_key}.csv',
        mime='text/csv',
        key=f'dl_{dl_key}',
        type='secondary',
    )


def render_token_chips(tokens: list[str], max_length: int) -> None:
    if not tokens:
        return
    shown = tokens[:48]
    chips = []
    for idx, tok in enumerate(shown):
        cls = 'tok-chip special' if (tok.startswith('[') and tok.endswith(']')) else (
            'tok-chip subword' if tok.startswith('##') else 'tok-chip'
        )
        chips.append(
            f'<span class="{cls}" style="animation-delay:{min(idx * 16, 420)}ms">{html.escape(tok)}</span>'
        )
    extra = f'<span class="tok-chip special">+{len(tokens) - len(shown)} token lainnya</span>' if len(tokens) > len(shown) else ''
    st.markdown(
        f'<div class="tok-wrap">'
        f'<div class="tok-head">'
        f'<span>TOKENISASI WORDPIECE ASLI BERT</span>'
        f'<span>{len(tokens)} / {max_length} token</span>'
        f'</div>'
        f'<div class="tok-cloud">{"".join(chips)}{extra}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
