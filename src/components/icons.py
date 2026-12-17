from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parents[1] / 'assets'
ICONS_DIR = ASSETS_DIR / 'icons'


def load_svg(name: str) -> str:
    """Read a custom local SVG asset from src/assets/icons/."""
    return (ICONS_DIR / f'{name}.svg').read_text(encoding='utf-8').strip()


ARROW_RIGHT_SVG = (
    '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M5 12h14"/><path d="m13 6 6 6-6 6"/></svg>'
)

ARROW_UP_SVG = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M12 19V5"/><path d="m5 12 7-7 7 7"/></svg>'
)


def sentiment_svg(sentiment: str) -> str:
    """Return a clean outline SVG icon matching predicted sentiment."""
    low = sentiment.lower()
    if low == 'positive':
        return (
            '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#168655" '
            'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            '<circle cx="12" cy="12" r="10"/><path d="M8 14s1.5 2 4 2 4-2 4-2"/>'
            '<line x1="9" y1="9" x2="9.01" y2="9"/><line x1="15" y1="9" x2="15.01" y2="9"/></svg>'
        )
    if low == 'negative':
        return (
            '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#C53434" '
            'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            '<circle cx="12" cy="12" r="10"/><path d="M16 16s-1.5-2-4-2-4 2-4 2"/>'
            '<line x1="9" y1="9" x2="9.01" y2="9"/><line x1="15" y1="9" x2="15.01" y2="9"/></svg>'
        )
    return (
        '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#143DFF" '
        'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="12" cy="12" r="10"/><line x1="8" y1="15" x2="16" y2="15"/>'
        '<line x1="9" y1="9" x2="9.01" y2="9"/><line x1="15" y1="9" x2="15.01" y2="9"/></svg>'
    )
