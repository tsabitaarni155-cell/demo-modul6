import html
import pandas as pd
import streamlit as st
from components.icons import load_svg, sentiment_svg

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


def render_empty_state(icon_name: str, title: str, subtitle: str) -> None:
    svg = load_svg(icon_name)
    st.markdown(
        f'<div class="studio-empty">'
        f'<div class="empty-icon">{svg}</div>'
        f'<strong>{html.escape(title)}</strong>'
        f'<p>{html.escape(subtitle)}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_probability_bars(
    items: list[tuple[str, float]],
    tone: str = 'blue',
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
        delay = idx * 55
        rows.append(
            f'<div class="prob-row">'
            f'<span class="prob-name">{html.escape(_display_label(label))}</span>'
            f'<div class="prob-track"><div class="{fill_cls}" style="width:{pct:.2f}%;animation-delay:{delay}ms"></div></div>'
            f'<span class="prob-pct">{prob:.2%}</span>'
            f'</div>'
        )
    st.markdown('<div>' + ''.join(rows) + '</div>', unsafe_allow_html=True)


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
    elif tone == 'blue':
        card_cls += ' accent-blue'
    elif tone == 'charcoal':
        card_cls += ' accent-charcoal'

    latency_html = f'<span>Waktu inferensi: {elapsed * 1000:.1f} ms</span>' if elapsed is not None else ''
    st.markdown(
        f'<div class="pred-reveal">'
        f'<div class="{card_cls}">'
        f'<div class="pred-kicker">Kelas Terprediksi</div>'
        f'<div class="pred-class-row">'
        f'<span class="pred-class-value">{html.escape(_display_label(top_label))}</span>'
        f'{icon_html}'
        f'</div>'
        f'<div class="pred-metrics-inline">'
        f'<span>Keyakinan: {top_prob:.2%}</span>'
        f'{latency_html}'
        f'</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if fixed_class_order:
        bar_items = [(c, values.get(c, 0.0)) for c in fixed_class_order if c in values]
        render_probability_bars(bar_items, tone='charcoal' if tone == 'charcoal' else 'blue', fixed_order=True)
    else:
        render_probability_bars(ranked, tone='charcoal' if tone == 'charcoal' else 'blue', fixed_order=False)

    st.write('')
    st.download_button(
        'Unduh hasil prediksi (.csv)',
        pd.DataFrame(ranked, columns=['kelas', 'probabilitas']).to_csv(index=False),
        file_name=f'{dl_key}.csv',
        mime='text/csv',
        key=dl_key,
    )


def render_token_chips(tokens: list[str], max_len: int) -> None:
    if not tokens:
        return
    chips = []
    for i, tok in enumerate(tokens):
        is_spec = tok in ('[CLS]', '[SEP]', '[UNK]', '[PAD]')
        cls = 'tok-pill special' if is_spec else 'tok-pill'
        delay = min(i * 22, 440)
        chips.append(
            f'<span class="{cls}" style="animation-delay:{delay}ms">{html.escape(tok)}</span>'
        )
    st.markdown(
        f'<div class="token-stream">'
        f'<div class="token-stream-head"><span>Tokenisasi WordPiece BERT</span><span>{len(tokens)} / {max_len} token</span></div>'
        f'<div class="token-wrap">{"".join(chips)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
