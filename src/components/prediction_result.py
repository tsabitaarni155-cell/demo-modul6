import csv
import html
import io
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


def _ranked_csv(ranked: list[tuple[str, float]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(['kelas', 'probabilitas'])
    for raw_label, prob in ranked:
        writer.writerow([raw_label, prob])
    return buf.getvalue()


def render_empty_state(icon_name: str, title: str, subtitle: str) -> None:
    svg = load_svg(icon_name)
    st.markdown(
        f'<div class="studio-empty">'
        f'<div class="empty-icon" aria-hidden="true">{svg}</div>'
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
    elif tone == 'blue':
        card_cls += ' accent-blue'
    elif tone == 'charcoal':
        card_cls += ' accent-charcoal'

    latency_html = f'<span>Waktu proses: {elapsed * 1000:.1f} ms</span>' if elapsed is not None else ''
    st.markdown(
        f'<div class="pred-reveal" aria-live="polite">'
        f'<div class="{card_cls}">'
        f'<div class="pred-kicker">Hasil Prediksi</div>'
        f'<div class="pred-class-row">'
        f'<span class="pred-class-value">{html.escape(_display_label(top_label))}</span>'
        f'<span class="pred-top-pct">{top_prob:.2%}</span>'
        f'{icon_html}'
        f'</div>'
        f'<div class="pred-metrics-inline">'
        f'<span>Keyakinan aktual: {top_prob:.2%}</span>'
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

    st.download_button(
        'Unduh CSV',
        _ranked_csv(ranked),
        file_name=f'{dl_key}.csv',
        mime='text/csv',
        key=dl_key,
    )


def render_token_chips(tokens: list[str], max_len: int) -> None:
    if not tokens:
        return
    chips = []
    for tok in tokens:
        is_spec = tok in ('[CLS]', '[SEP]', '[UNK]', '[PAD]')
        cls = 'tok-pill special' if is_spec else 'tok-pill'
        chips.append(f'<span class="{cls}">{html.escape(tok)}</span>')
    st.markdown(
        f'<div class="token-stream">'
        f'<div class="token-stream-head"><span>Token WordPiece asli BERT</span><span>{len(tokens)} / {max_len} token</span></div>'
        f'<div class="token-wrap">{"".join(chips)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
