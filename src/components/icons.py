import base64
from functools import lru_cache
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parents[1] / 'assets'
ICONS_DIR = ASSETS_DIR / 'icons'
SAMPLES_DIR = ASSETS_DIR / 'samples'
TERRACOTTA_DIR = ASSETS_DIR / 'terracotta'

KIND_TO_INDEX = {
    'image': 0,
    'text': 1,
    'tabular': 2,
    'digits': 3,
}


@lru_cache(maxsize=16)
def load_svg(name: str) -> str:
    """Read a custom local SVG asset from src/assets/icons/."""
    return (ICONS_DIR / f'{name}.svg').read_text(encoding='utf-8').strip()


@lru_cache(maxsize=8)
def sample_data_uri(filename: str) -> str:
    """Load an authentic dataset sample PNG as a lightweight inline data URI."""
    path = SAMPLES_DIR / filename
    if not path.is_file():
        return ''
    return 'data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode('ascii')


@lru_cache(maxsize=2)
def terracotta_hero_uri() -> str:
    """Return optimized ceramic hero photograph URI from src/assets/terracotta/."""
    webp = TERRACOTTA_DIR / 'hero.webp'
    if webp.is_file():
        return 'data:image/webp;base64,' + base64.b64encode(webp.read_bytes()).decode('ascii')
    png = TERRACOTTA_DIR / 'hero.png'
    if png.is_file():
        return 'data:image/png;base64,' + base64.b64encode(png.read_bytes()).decode('ascii')
    return ''


@lru_cache(maxsize=8)
def terracotta_svg(idx: int) -> str:
    """Read ceramic task symbol SVG (0..3) from src/assets/terracotta/."""
    path = TERRACOTTA_DIR / f'{idx}.svg'
    if not path.is_file():
        return ''
    return path.read_text(encoding='utf-8').strip()


@lru_cache(maxsize=8)
def terracotta_svg_uri(idx: int) -> str:
    """Return data URI for a terracotta ceramic task symbol SVG (0..3)."""
    raw = terracotta_svg(idx)
    if not raw:
        return ''
    return 'data:image/svg+xml;base64,' + base64.b64encode(raw.encode('utf-8')).decode('ascii')


ARROW_DOWN_SVG = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M12 5v14"/><path d="m6 13 6 6 6-6"/></svg>'
)

ARROW_RIGHT_SVG = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M5 12h14"/><path d="m13 6 6 6-6 6"/></svg>'
)

ARROW_UP_SVG = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M12 19V5"/><path d="m5 12 7-7 7 7"/></svg>'
)

FOUR_TILE_LOGO_SVG = (
    '<svg class="brand-tiles-svg" width="24" height="24" viewBox="0 0 24 24" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true" focusable="false">'
    '<rect x="1" y="1" width="10" height="10" rx="2.6" fill="#993E28"/>'
    '<rect x="13" y="1" width="10" height="10" rx="2.6" fill="#D88964"/>'
    '<rect x="1" y="13" width="10" height="10" rx="2.6" fill="#CB7554"/>'
    '<rect x="13" y="13" width="10" height="10" rx="2.6" fill="#AD5838"/>'
    '</svg>'
)


def hex_model_icon_svg(kind: str, size: int = 48) -> str:
    """Return the warm terracotta ceramic task badge SVG (preserves exported function name)."""
    idx = KIND_TO_INDEX.get(kind, 0)
    uri = terracotta_svg_uri(idx)
    if uri:
        return (
            f'<img class="tc-task-icon tc-task-{kind}" src="{uri}" '
            f'width="{size}" height="{size}" alt="" aria-hidden="true" decoding="async">'
        )
    return ''


def sentiment_svg(sentiment: str) -> str:
    """Return a clean outline SVG icon matching predicted sentiment in warm editorial tones."""
    low = sentiment.lower()
    if low == 'positive':
        return (
            '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#2D6E4E" '
            'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            '<circle cx="12" cy="12" r="10"/><path d="M8 14s1.5 2 4 2 4-2 4-2"/>'
            '<line x1="9" y1="9" x2="9.01" y2="9"/><line x1="15" y1="9" x2="15.01" y2="9"/></svg>'
        )
    if low == 'negative':
        return (
            '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#A63228" '
            'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            '<circle cx="12" cy="12" r="10"/><path d="M16 16s-1.5-2-4-2-4 2-4 2"/>'
            '<line x1="9" y1="9" x2="9.01" y2="9"/><line x1="15" y1="9" x2="15.01" y2="9"/></svg>'
        )
    return (
        '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#624B40" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="12" cy="12" r="10"/><line x1="8" y1="15" x2="16" y2="15"/>'
        '<line x1="9" y1="9" x2="9.01" y2="9"/><line x1="15" y1="9" x2="15.01" y2="9"/></svg>'
    )
