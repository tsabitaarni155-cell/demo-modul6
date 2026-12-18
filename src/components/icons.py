from functools import lru_cache
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parents[1] / 'assets'
ICONS_DIR = ASSETS_DIR / 'icons'


@lru_cache(maxsize=16)
def load_svg(name: str) -> str:
    """Read a custom local SVG asset from src/assets/icons/."""
    return (ICONS_DIR / f'{name}.svg').read_text(encoding='utf-8').strip()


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


def hero_flow_svg() -> str:
    """Open architectural Swiss blueprint SVG integrated directly on the canvas (no floating box card, no prediction numbers)."""
    return (
        '<svg class="hero-flow-svg" viewBox="0 0 490 250" width="100%" fill="none" '
        'xmlns="http://www.w3.org/2000/svg" aria-hidden="true" focusable="false">'
        '<defs>'
        '<radialGradient id="hfStageTint" cx="52%" cy="50%" r="48%">'
        '<stop offset="0%" stop-color="#143DFF" stop-opacity="0.09"/>'
        '<stop offset="65%" stop-color="#143DFF" stop-opacity="0.02"/>'
        '<stop offset="100%" stop-color="#143DFF" stop-opacity="0"/>'
        '</radialGradient>'
        '<pattern id="hfHexGrid" width="30" height="26" patternUnits="userSpaceOnUse">'
        '<path d="M15 0L30 6.5V19.5L15 26L0 19.5V6.5Z" fill="none" stroke="#141414" stroke-opacity="0.045" stroke-width="0.8"/>'
        '</pattern>'
        '</defs>'
        # Open architectural blueprint mesh (fades cleanly via mask-free corner registration ticks)
        '<rect x="8" y="8" width="474" height="234" rx="12" fill="url(#hfHexGrid)"/>'
        '<ellipse class="hf-aura" cx="250" cy="125" rx="140" ry="96" fill="url(#hfStageTint)"/>'
        # Subtle Swiss registration crosshairs at corners
        '<g stroke="#CFD4DF" stroke-width="1" stroke-linecap="round">'
        '<path d="M12 18V12H18M472 12H478V18M12 232V238H18M472 238H478V232"/>'
        '<line x1="250" y1="16" x2="250" y2="234" stroke-dasharray="2 4" stroke-opacity="0.55"/>'
        '</g>'
        # Static hairline blueprint tracks
        '<g stroke="#D9DDE7" stroke-width="1.1">'
        '<path d="M116 52 C164 52 178 117 212 123"/>'
        '<line x1="116" y1="125" x2="212" y2="125"/>'
        '<path d="M116 198 C164 198 178 133 212 127"/>'
        '<path d="M288 121 C324 115 338 66 370 66"/>'
        '<line x1="288" y1="125" x2="370" y2="125"/>'
        '<path d="M288 129 C324 135 338 184 370 184"/>'
        '</g>'
        # Left modality nodes (Image frame, Text tokens, Tabular grid)
        '<g class="hf-inputs">'
        # 1. Image modality
        '<g class="hf-chip hf-chip-1">'
        '<rect x="20" y="28" width="96" height="48" rx="8" fill="#FFFFFF" stroke="#E0E3EB" stroke-width="1.15"/>'
        '<path d="M37 42h-2.5v2.5M51.5 42H54v2.5M37 59h-2.5v-2.5M51.5 59H54v-2.5" stroke="#141414" stroke-width="1.35" stroke-linecap="round"/>'
        '<circle cx="41.5" cy="47.5" r="1.7" fill="#143DFF"/>'
        '<path d="M37.5 55.5l4.2-4.2 3 2.8 2.5-2.3 3.8 3.7" stroke="#143DFF" stroke-width="1.35" stroke-linecap="round" stroke-linejoin="round"/>'
        '<text x="64" y="49" fill="#141414" font-family="IBM Plex Mono,monospace" font-size="9.5" font-weight="500" letter-spacing="0.06em">CITRA</text>'
        '<line x1="64" y1="56" x2="100" y2="56" stroke="#D8DCE6" stroke-width="2" stroke-linecap="round"/>'
        '</g>'
        # 2. Text modality
        '<g class="hf-chip hf-chip-2">'
        '<rect x="20" y="101" width="96" height="48" rx="8" fill="#FFFFFF" stroke="#E0E3EB" stroke-width="1.15"/>'
        '<line x1="34" y1="118" x2="53" y2="118" stroke="#143DFF" stroke-width="2" stroke-linecap="round"/>'
        '<line x1="34" y1="125" x2="49" y2="125" stroke="#141414" stroke-width="1.6" stroke-linecap="round"/>'
        '<line x1="34" y1="132" x2="45" y2="132" stroke="#8C919E" stroke-width="1.6" stroke-linecap="round"/>'
        '<text x="64" y="122" fill="#141414" font-family="IBM Plex Mono,monospace" font-size="9.5" font-weight="500" letter-spacing="0.06em">TEKS</text>'
        '<line x1="64" y1="129" x2="96" y2="129" stroke="#D8DCE6" stroke-width="2" stroke-linecap="round"/>'
        '</g>'
        # 3. Tabular modality
        '<g class="hf-chip hf-chip-3">'
        '<rect x="20" y="174" width="96" height="48" rx="8" fill="#FFFFFF" stroke="#E0E3EB" stroke-width="1.15"/>'
        '<rect x="33" y="187" width="22" height="22" rx="3" stroke="#141414" stroke-width="1.35"/>'
        '<line x1="33" y1="194" x2="55" y2="194" stroke="#E0E3EB" stroke-width="1"/>'
        '<line x1="44" y1="187" x2="44" y2="209" stroke="#E0E3EB" stroke-width="1"/>'
        '<rect x="35.5" y="196.5" width="6" height="10" rx="1" fill="#143DFF"/>'
        '<rect x="46.5" y="199.5" width="6" height="7" rx="1" fill="#141414" fill-opacity="0.72"/>'
        '<text x="64" y="195" fill="#141414" font-family="IBM Plex Mono,monospace" font-size="9.5" font-weight="500" letter-spacing="0.06em">TABEL</text>'
        '<line x1="64" y1="202" x2="100" y2="202" stroke="#D8DCE6" stroke-width="2" stroke-linecap="round"/>'
        '</g>'
        '</g>'
        # Three short electric-blue paths (one-shot 70ms stagger)
        '<g class="hf-paths" stroke="#143DFF" stroke-width="1.75" stroke-linecap="round">'
        '<path class="hf-path hf-path-1" d="M116 52 C164 52 178 117 212 123" pathLength="100"/>'
        '<path class="hf-path hf-path-2" d="M116 125 L212 125" pathLength="100"/>'
        '<path class="hf-path hf-path-3" d="M116 198 C164 198 178 133 212 127" pathLength="100"/>'
        '</g>'
        # Signal pulse dots traveling to central hexagonal node
        '<circle class="hf-pulse hf-pulse-1" cx="116" cy="52" r="3.6" fill="#143DFF"/>'
        '<circle class="hf-pulse hf-pulse-2" cx="116" cy="125" r="3.8" fill="#143DFF"/>'
        '<circle class="hf-pulse hf-pulse-3" cx="116" cy="198" r="3.6" fill="#143DFF"/>'
        # One-shot ripple ring expanding from central hexagonal node
        '<path class="hf-ripple" d="M250 79 L290 102 V148 L250 171 L210 148 V102 Z" '
        'fill="none" stroke="#143DFF" stroke-width="1.4" stroke-linejoin="round"/>'
        # Central architectural hexagonal node
        '<g class="hf-hex-node">'
        '<path class="hf-hex-halo" d="M250 74 L294 99.5 V150.5 L250 176 L206 150.5 V99.5 Z" '
        'fill="#143DFF" fill-opacity="0.05" stroke="#143DFF" stroke-opacity="0.24" stroke-width="1.1" stroke-linejoin="round"/>'
        '<path class="hf-hex-outer" d="M250 85 L284.5 105 V145 L250 165 L215.5 145 V105 Z" '
        'fill="#FFFFFF" stroke="#143DFF" stroke-width="1.75" stroke-linejoin="round"/>'
        '<path class="hf-hex-inner" d="M250 99 L272.5 112 V138 L250 151 L227.5 138 V112 Z" '
        'fill="#143DFF" fill-opacity="0.08" stroke="#143DFF" stroke-width="1.15" stroke-opacity="0.48" stroke-linejoin="round"/>'
        '<g class="hf-hex-vertices">'
        '<circle cx="250" cy="85" r="2.3" fill="#143DFF"/>'
        '<circle cx="284.5" cy="105" r="2.3" fill="#143DFF"/>'
        '<circle cx="284.5" cy="145" r="2.3" fill="#143DFF"/>'
        '<circle cx="250" cy="165" r="2.3" fill="#143DFF"/>'
        '<circle cx="215.5" cy="145" r="2.3" fill="#143DFF"/>'
        '<circle cx="215.5" cy="105" r="2.3" fill="#143DFF"/>'
        '</g>'
        '<circle class="hf-core-dot" cx="250" cy="125" r="5" fill="#143DFF"/>'
        '</g>'
        # Right output tracks (clean geometric bars, zero prediction numbers)
        '<g class="hf-outputs">'
        '<g class="hf-out-row hf-out-1">'
        '<path d="M288 121 C324 115 338 66 370 66" stroke="#143DFF" stroke-width="1.7" stroke-linecap="round"/>'
        '<rect x="372" y="48" width="96" height="36" rx="8" fill="#FFFFFF" stroke="#143DFF" stroke-opacity="0.35" stroke-width="1.2"/>'
        '<rect x="383" y="59" width="14" height="14" rx="4" fill="#143DFF"/>'
        '<path d="M387 66.2l2 2 4-4.2" stroke="#FFFFFF" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'
        '<rect class="hf-out-bar" x="404" y="61" width="52" height="4.5" rx="2.25" fill="#143DFF"/>'
        '<rect x="404" y="69" width="32" height="3.5" rx="1.75" fill="#DFE4F2"/>'
        '</g>'
        '<g class="hf-out-row hf-out-2">'
        '<path d="M288 125 L370 125" stroke="#143DFF" stroke-width="1.5" stroke-linecap="round" stroke-opacity="0.55"/>'
        '<rect x="372" y="107" width="96" height="36" rx="8" fill="#FFFFFF" stroke="#E0E3EB" stroke-width="1.15"/>'
        '<rect x="383" y="118" width="14" height="14" rx="4" fill="#F3F4F6" stroke="#D2D6E0" stroke-width="1"/>'
        '<rect class="hf-out-bar" x="404" y="120" width="34" height="4.5" rx="2.25" fill="#5E626E" fill-opacity="0.65"/>'
        '<rect x="404" y="128" width="22" height="3.5" rx="1.75" fill="#E8EBF2"/>'
        '</g>'
        '<g class="hf-out-row hf-out-3">'
        '<path d="M288 129 C324 135 338 184 370 184" stroke="#143DFF" stroke-width="1.4" stroke-linecap="round" stroke-opacity="0.38"/>'
        '<rect x="372" y="166" width="96" height="36" rx="8" fill="#FFFFFF" stroke="#E0E3EB" stroke-width="1.15"/>'
        '<rect x="383" y="177" width="14" height="14" rx="4" fill="#F3F4F6" stroke="#DCE0E8" stroke-width="1"/>'
        '<rect class="hf-out-bar" x="404" y="179" width="20" height="4.5" rx="2.25" fill="#B9C0CE"/>'
        '<rect x="404" y="187" width="14" height="3.5" rx="1.75" fill="#ECEEF3"/>'
        '</g>'
        '</g>'
        '</svg>'
    )


def hex_model_icon_svg(kind: str, size: int = 48) -> str:
    """Double-layered hexagonal icon with Swiss geometric glyph and single-cycle micro-animation per model."""
    hex_shell = (
        '<path class="hex-bg" d="M24 2.5 L42.8 13.3 V34.7 L24 45.5 L5.2 34.7 V13.3 Z" '
        'stroke-width="1.35" stroke-linejoin="round"/>'
        '<path class="hex-inner-ring" d="M24 6.5 L39.2 15.2 V32.8 L24 41.5 L8.8 32.8 V15.2 Z" '
        'fill="none" stroke="currentColor" stroke-opacity="0.1" stroke-width="1" stroke-linejoin="round"/>'
    )
    if kind == 'image':
        inner = (
            '<path d="M17.5 15.5h-2a1.8 1.8 0 0 0-1.8 1.8v2M30.5 15.5h2a1.8 1.8 0 0 1 1.8 1.8v2'
            'M17.5 32.5h-2a1.8 1.8 0 0 1-1.8-1.8v-2M30.5 32.5h2a1.8 1.8 0 0 0 1.8-1.8v-2" '
            'stroke="currentColor" stroke-width="1.55" stroke-linecap="round"/>'
            '<circle cx="20.5" cy="21" r="1.65" fill="currentColor"/>'
            '<path d="M17.5 29.2l4.2-4.2 3 2.8 2.8-2.6 3.5 4" stroke="currentColor" stroke-width="1.45" stroke-linecap="round" stroke-linejoin="round"/>'
            '<line class="icon-img-scan" x1="14" y1="17.5" x2="34" y2="17.5" stroke="#143DFF" stroke-width="1.85" stroke-linecap="round"/>'
        )
        cls = 'hex-svg hex-image'
    elif kind == 'text':
        inner = (
            '<rect x="14.5" y="15.5" width="19" height="17" rx="3" stroke="currentColor" stroke-opacity="0.28" stroke-width="1.25"/>'
            '<line class="icon-txt-l1" x1="18" y1="20" x2="30" y2="20" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"/>'
            '<line class="icon-txt-l2" x1="18" y1="24.5" x2="27.5" y2="24.5" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"/>'
            '<line class="icon-txt-l3" x1="18" y1="29" x2="24.5" y2="29" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"/>'
        )
        cls = 'hex-svg hex-text'
    elif kind == 'tabular':
        inner = (
            '<line x1="14" y1="32" x2="34" y2="32" stroke="currentColor" stroke-width="1.45" stroke-linecap="round"/>'
            '<rect class="icon-tab-c1" x="16.5" y="21" width="5.5" height="11" rx="1.4" fill="currentColor"/>'
            '<rect class="icon-tab-c2" x="26" y="15.5" width="5.5" height="16.5" rx="1.4" fill="currentColor" fill-opacity="0.65"/>'
            '<circle cx="19.25" cy="17.5" r="1.4" fill="currentColor" fill-opacity="0.42"/>'
        )
        cls = 'hex-svg hex-tabular'
    else:
        inner = (
            '<rect class="icon-px p1" x="15.5" y="15.5" width="4.6" height="4.6" rx="1" fill="currentColor"/>'
            '<rect class="icon-px p2" x="21.7" y="15.5" width="4.6" height="4.6" rx="1" fill="currentColor"/>'
            '<rect class="icon-px p3" x="27.9" y="15.5" width="4.6" height="4.6" rx="1" fill="currentColor" fill-opacity="0.28"/>'
            '<rect class="icon-px p4" x="15.5" y="21.7" width="4.6" height="4.6" rx="1" fill="currentColor" fill-opacity="0.28"/>'
            '<rect class="icon-px p5" x="21.7" y="21.7" width="4.6" height="4.6" rx="1" fill="currentColor"/>'
            '<rect class="icon-px p6" x="27.9" y="21.7" width="4.6" height="4.6" rx="1" fill="currentColor"/>'
            '<rect class="icon-px p7" x="15.5" y="27.9" width="4.6" height="4.6" rx="1" fill="currentColor"/>'
            '<rect class="icon-px p8" x="21.7" y="27.9" width="4.6" height="4.6" rx="1" fill="currentColor" fill-opacity="0.28"/>'
            '<rect class="icon-px p9" x="27.9" y="27.9" width="4.6" height="4.6" rx="1" fill="currentColor"/>'
        )
        cls = 'hex-svg hex-digits'

    return (
        f'<svg class="{cls}" width="{size}" height="{size}" viewBox="0 0 48 48" fill="none" '
        f'xmlns="http://www.w3.org/2000/svg" aria-hidden="true" focusable="false">'
        f'{hex_shell}{inner}</svg>'
    )


def sentiment_svg(sentiment: str) -> str:
    """Return a clean outline SVG icon matching predicted sentiment."""
    low = sentiment.lower()
    if low == 'positive':
        return (
            '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#168655" '
            'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            '<circle cx="12" cy="12" r="10"/><path d="M8 14s1.5 2 4 2 4-2 4-2"/>'
            '<line x1="9" y1="9" x2="9.01" y2="9"/><line x1="15" y1="9" x2="15.01" y2="9"/></svg>'
        )
    if low == 'negative':
        return (
            '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#C53434" '
            'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            '<circle cx="12" cy="12" r="10"/><path d="M16 16s-1.5-2-4-2-4 2-4 2"/>'
            '<line x1="9" y1="9" x2="9.01" y2="9"/><line x1="15" y1="9" x2="15.01" y2="9"/></svg>'
        )
    return (
        '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#143DFF" '
        'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="12" cy="12" r="10"/><line x1="8" y1="15" x2="16" y2="15"/>'
        '<line x1="9" y1="9" x2="9.01" y2="9"/><line x1="15" y1="9" x2="15.01" y2="9"/></svg>'
    )
