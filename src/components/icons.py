from functools import lru_cache
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parents[1] / 'assets'
ICONS_DIR = ASSETS_DIR / 'icons'


@lru_cache(maxsize=16)
def load_svg(name: str) -> str:
    """Read a custom local SVG asset from src/assets/icons/."""
    return (ICONS_DIR / f'{name}.svg').read_text(encoding='utf-8').strip()


ARROW_DOWN_SVG = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M12 5v14"/><path d="m6 13 6 6 6-6"/></svg>'
)

ARROW_RIGHT_SVG = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M5 12h14"/><path d="m13 6 6 6-6 6"/></svg>'
)

ARROW_UP_SVG = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M12 19V5"/><path d="m5 12 7-7 7 7"/></svg>'
)


def hero_flow_svg() -> str:
    """Layered modern architectural SVG with subtle hexagonal mesh, 3 input modalities, hexagonal inference node, and 3 output branches (no prediction numbers)."""
    return (
        '<svg class="hero-flow-svg" viewBox="0 0 490 256" width="100%" fill="none" '
        'xmlns="http://www.w3.org/2000/svg" aria-hidden="true" focusable="false">'
        '<defs>'
        '<radialGradient id="hfGlow" cx="52%" cy="50%" r="48%">'
        '<stop offset="0%" stop-color="#143DFF" stop-opacity="0.14"/>'
        '<stop offset="60%" stop-color="#143DFF" stop-opacity="0.04"/>'
        '<stop offset="100%" stop-color="#143DFF" stop-opacity="0"/>'
        '</radialGradient>'
        '<linearGradient id="hfCardBg" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0%" stop-color="#FFFFFF"/>'
        '<stop offset="100%" stop-color="#F6F8FF"/>'
        '</linearGradient>'
        '<pattern id="hfHexMesh" width="28" height="24.25" patternUnits="userSpaceOnUse">'
        '<path d="M14 0L28 6.06V18.19L14 24.25L0 18.19V6.06Z" fill="none" stroke="#143DFF" stroke-opacity="0.07" stroke-width="0.85"/>'
        '</pattern>'
        '<filter id="hfShadow" x="-12%" y="-12%" width="124%" height="132%">'
        '<feDropShadow dx="0" dy="3" stdDeviation="4" flood-color="#141414" flood-opacity="0.06"/>'
        '</filter>'
        '</defs>'
        # Framed honeycomb stage card
        '<rect x="6" y="6" width="478" height="244" rx="20" fill="url(#hfCardBg)" stroke="#E5E7EC" stroke-width="1.2"/>'
        '<rect x="6" y="6" width="478" height="244" rx="20" fill="url(#hfHexMesh)"/>'
        '<ellipse class="hf-aura" cx="250" cy="128" rx="135" ry="96" fill="url(#hfGlow)"/>'
        # Subtle track guides
        '<g stroke="#D8DFEE" stroke-width="1.1">'
        '<path d="M108 56 C158 56 172 120 212 126"/>'
        '<line x1="108" y1="128" x2="212" y2="128"/>'
        '<path d="M108 200 C158 200 172 136 212 130"/>'
        '<path d="M290 124 C328 118 340 68 372 68"/>'
        '<line x1="290" y1="128" x2="372" y2="128"/>'
        '<path d="M290 132 C328 138 340 188 372 188"/>'
        '</g>'
        # Left modality cards (Image frame, Text tokens, Tabular grid)
        '<g class="hf-inputs" filter="url(#hfShadow)">'
        # 1. Image frame card
        '<g class="hf-chip hf-chip-1">'
        '<rect x="24" y="30" width="84" height="52" rx="12" fill="#FFFFFF" stroke="#DFE3EE" stroke-width="1.2"/>'
        '<rect x="36" y="40" width="32" height="32" rx="7" fill="#F4F6FF" stroke="#143DFF" stroke-opacity="0.25" stroke-width="1.1"/>'
        '<path d="M44 47h-2a1.5 1.5 0 0 0-1.5 1.5v2M60 47h2a1.5 1.5 0 0 1 1.5 1.5v2M44 65h-2a1.5 1.5 0 0 1-1.5-1.5v-2M60 65h2a1.5 1.5 0 0 0 1.5-1.5v-2" stroke="#141414" stroke-width="1.3" stroke-linecap="round"/>'
        '<circle cx="48.5" cy="52" r="2" fill="#143DFF"/>'
        '<path d="M44 61l5-5 3.5 3.2 2.8-2.6 4.7 4.4" stroke="#143DFF" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>'
        '<rect x="75" y="47" width="22" height="4.5" rx="2.2" fill="#141414" fill-opacity="0.75"/>'
        '<rect x="75" y="56" width="16" height="4" rx="2" fill="#9AA2B5"/>'
        '</g>'
        # 2. Text tokens card
        '<g class="hf-chip hf-chip-2">'
        '<rect x="24" y="102" width="84" height="52" rx="12" fill="#FFFFFF" stroke="#DFE3EE" stroke-width="1.2"/>'
        '<rect x="35" y="114" width="22" height="10" rx="4" fill="#143DFF" fill-opacity="0.14" stroke="#143DFF" stroke-opacity="0.45" stroke-width="1"/>'
        '<rect x="61" y="114" width="35" height="10" rx="4" fill="#F3F4F6" stroke="#DFE3EE" stroke-width="1"/>'
        '<rect x="35" y="130" width="38" height="10" rx="4" fill="#F3F4F6" stroke="#DFE3EE" stroke-width="1"/>'
        '<rect x="77" y="130" width="19" height="10" rx="4" fill="#143DFF" fill-opacity="0.14" stroke="#143DFF" stroke-opacity="0.45" stroke-width="1"/>'
        '<line x1="40" y1="119" x2="52" y2="119" stroke="#143DFF" stroke-width="1.6" stroke-linecap="round"/>'
        '<line x1="66" y1="119" x2="90" y2="119" stroke="#5E626E" stroke-width="1.5" stroke-linecap="round"/>'
        '<line x1="40" y1="135" x2="66" y2="135" stroke="#141414" stroke-width="1.5" stroke-linecap="round"/>'
        '</g>'
        # 3. Tabular grid card
        '<g class="hf-chip hf-chip-3">'
        '<rect x="24" y="174" width="84" height="52" rx="12" fill="#FFFFFF" stroke="#DFE3EE" stroke-width="1.2"/>'
        '<rect x="36" y="185" width="60" height="30" rx="5" fill="#FAFAFA" stroke="#141414" stroke-opacity="0.7" stroke-width="1.3"/>'
        '<line x1="36" y1="194" x2="96" y2="194" stroke="#E5E7EC" stroke-width="1.1"/>'
        '<line x1="56" y1="185" x2="56" y2="215" stroke="#E5E7EC" stroke-width="1.1"/>'
        '<line x1="76" y1="185" x2="76" y2="215" stroke="#E5E7EC" stroke-width="1.1"/>'
        '<rect x="40" y="198" width="12" height="13" rx="2" fill="#143DFF"/>'
        '<rect x="60" y="202" width="12" height="9" rx="2" fill="#141414" fill-opacity="0.72"/>'
        '<rect x="80" y="196" width="12" height="15" rx="2" fill="#143DFF" fill-opacity="0.45"/>'
        '</g>'
        '</g>'
        # Three animated electric-blue paths (one-shot 70ms stagger)
        '<g class="hf-paths" stroke="#143DFF" stroke-width="1.9" stroke-linecap="round">'
        '<path class="hf-path hf-path-1" d="M108 56 C158 56 172 120 212 126" pathLength="100"/>'
        '<path class="hf-path hf-path-2" d="M108 128 L212 128" pathLength="100"/>'
        '<path class="hf-path hf-path-3" d="M108 200 C158 200 172 136 212 130" pathLength="100"/>'
        '</g>'
        # Signal pulse dots traveling along paths into hexagonal core
        '<circle class="hf-pulse hf-pulse-1" cx="108" cy="56" r="4" fill="#143DFF"/>'
        '<circle class="hf-pulse hf-pulse-2" cx="108" cy="128" r="4.2" fill="#143DFF"/>'
        '<circle class="hf-pulse hf-pulse-3" cx="108" cy="200" r="4" fill="#143DFF"/>'
        # One-shot ripple ring expanding from central hexagonal node
        '<path class="hf-ripple" d="M251 82 L291 105 V151 L251 174 L211 151 V105 Z" '
        'fill="none" stroke="#143DFF" stroke-width="1.6" stroke-linejoin="round"/>'
        # Central layered hexagonal inference node
        '<g class="hf-hex-node" filter="url(#hfShadow)">'
        '<path class="hf-hex-halo" d="M251 77 L295 102.5 V153.5 L251 179 L207 153.5 V102.5 Z" '
        'fill="#143DFF" fill-opacity="0.07" stroke="#143DFF" stroke-opacity="0.25" stroke-width="1.2" stroke-linejoin="round"/>'
        '<path class="hf-hex-outer" d="M251 87 L286 107.5 V148.5 L251 169 L216 148.5 V107.5 Z" '
        'fill="#FFFFFF" stroke="#143DFF" stroke-width="1.9" stroke-linejoin="round"/>'
        '<path class="hf-hex-inner" d="M251 101 L274 114.5 V141.5 L251 155 L228 141.5 V114.5 Z" '
        'fill="#143DFF" fill-opacity="0.09" stroke="#143DFF" stroke-width="1.2" stroke-opacity="0.5" stroke-linejoin="round"/>'
        '<g class="hf-hex-vertices">'
        '<circle cx="251" cy="87" r="2.6" fill="#143DFF"/>'
        '<circle cx="286" cy="107.5" r="2.6" fill="#143DFF"/>'
        '<circle cx="286" cy="148.5" r="2.6" fill="#143DFF"/>'
        '<circle cx="251" cy="169" r="2.6" fill="#143DFF"/>'
        '<circle cx="216" cy="148.5" r="2.6" fill="#143DFF"/>'
        '<circle cx="216" cy="107.5" r="2.6" fill="#143DFF"/>'
        '</g>'
        '<circle class="hf-core-dot" cx="251" cy="128" r="5.8" fill="#143DFF"/>'
        '</g>'
        # Right layered output branches (no prediction numbers)
        '<g class="hf-outputs" filter="url(#hfShadow)">'
        '<g class="hf-out-row hf-out-1">'
        '<path d="M290 124 C328 118 340 68 372 68" stroke="#143DFF" stroke-width="1.8" stroke-linecap="round"/>'
        '<rect x="374" y="48" width="92" height="40" rx="11" fill="#FFFFFF" stroke="#143DFF" stroke-opacity="0.35" stroke-width="1.3"/>'
        '<circle cx="390" cy="68" r="8" fill="#143DFF"/>'
        '<path d="M386.6 68.2l2.3 2.3 4.6-4.7" stroke="#FFFFFF" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>'
        '<rect class="hf-out-bar" x="404" y="61" width="50" height="5.5" rx="2.75" fill="#143DFF"/>'
        '<rect x="404" y="70.5" width="32" height="4.5" rx="2.25" fill="#DCE2F2"/>'
        '</g>'
        '<g class="hf-out-row hf-out-2">'
        '<path d="M290 128 L372 128" stroke="#143DFF" stroke-width="1.6" stroke-linecap="round" stroke-opacity="0.6"/>'
        '<rect x="374" y="108" width="92" height="40" rx="11" fill="#FFFFFF" stroke="#E5E7EC" stroke-width="1.2"/>'
        '<circle cx="390" cy="128" r="7" fill="#F3F4F6" stroke="#C7CDD8" stroke-width="1.2"/>'
        '<rect class="hf-out-bar" x="404" y="121" width="34" height="5.5" rx="2.75" fill="#5E626E" fill-opacity="0.65"/>'
        '<rect x="404" y="130.5" width="22" height="4.5" rx="2.25" fill="#E8EBF2"/>'
        '</g>'
        '<g class="hf-out-row hf-out-3">'
        '<path d="M290 132 C328 138 340 188 372 188" stroke="#143DFF" stroke-width="1.5" stroke-linecap="round" stroke-opacity="0.4"/>'
        '<rect x="374" y="168" width="92" height="40" rx="11" fill="#FFFFFF" stroke="#E5E7EC" stroke-width="1.2"/>'
        '<circle cx="390" cy="188" r="7" fill="#F3F4F6" stroke="#D8DCE5" stroke-width="1.2"/>'
        '<rect class="hf-out-bar" x="404" y="181" width="22" height="5.5" rx="2.75" fill="#B9C0CE"/>'
        '<rect x="404" y="190.5" width="16" height="4.5" rx="2.25" fill="#ECEEF3"/>'
        '</g>'
        '</g>'
        '</svg>'
    )


def hex_model_icon_svg(kind: str, size: int = 48) -> str:
    """Double-layered hexagonal icon with Swiss geometric glyph and single-cycle micro-animation per model."""
    hex_shell = (
        '<path class="hex-bg" d="M24 2.5 L42.8 13.3 V34.7 L24 45.5 L5.2 34.7 V13.3 Z" '
        'stroke-width="1.4" stroke-linejoin="round"/>'
        '<path class="hex-inner-ring" d="M24 6.5 L39.2 15.2 V32.8 L24 41.5 L8.8 32.8 V15.2 Z" '
        'fill="none" stroke="currentColor" stroke-opacity="0.1" stroke-width="1" stroke-linejoin="round"/>'
    )
    if kind == 'image':
        inner = (
            '<path d="M17.5 15.5h-2a1.8 1.8 0 0 0-1.8 1.8v2M30.5 15.5h2a1.8 1.8 0 0 1 1.8 1.8v2'
            'M17.5 32.5h-2a1.8 1.8 0 0 1-1.8-1.8v-2M30.5 32.5h2a1.8 1.8 0 0 0 1.8-1.8v-2" '
            'stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>'
            '<circle cx="20.5" cy="21" r="1.7" fill="currentColor"/>'
            '<path d="M17.5 29.2l4.2-4.2 3 2.8 2.8-2.6 3.5 4" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'
            '<line class="icon-img-scan" x1="14" y1="17.5" x2="34" y2="17.5" stroke="#143DFF" stroke-width="1.9" stroke-linecap="round"/>'
        )
        cls = 'hex-svg hex-image'
    elif kind == 'text':
        inner = (
            '<rect x="14.5" y="15.5" width="19" height="17" rx="3.5" stroke="currentColor" stroke-opacity="0.28" stroke-width="1.3"/>'
            '<line class="icon-txt-l1" x1="18" y1="20" x2="30" y2="20" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>'
            '<line class="icon-txt-l2" x1="18" y1="24.5" x2="27.5" y2="24.5" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>'
            '<line class="icon-txt-l3" x1="18" y1="29" x2="24.5" y2="29" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>'
        )
        cls = 'hex-svg hex-text'
    elif kind == 'tabular':
        inner = (
            '<line x1="14" y1="32" x2="34" y2="32" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>'
            '<rect class="icon-tab-c1" x="16.5" y="21" width="5.5" height="11" rx="1.6" fill="currentColor"/>'
            '<rect class="icon-tab-c2" x="26" y="15.5" width="5.5" height="16.5" rx="1.6" fill="currentColor" fill-opacity="0.65"/>'
            '<circle cx="19.25" cy="17.5" r="1.5" fill="currentColor" fill-opacity="0.45"/>'
        )
        cls = 'hex-svg hex-tabular'
    else:
        inner = (
            '<rect class="icon-px p1" x="15.5" y="15.5" width="4.6" height="4.6" rx="1.1" fill="currentColor"/>'
            '<rect class="icon-px p2" x="21.7" y="15.5" width="4.6" height="4.6" rx="1.1" fill="currentColor"/>'
            '<rect class="icon-px p3" x="27.9" y="15.5" width="4.6" height="4.6" rx="1.1" fill="currentColor" fill-opacity="0.28"/>'
            '<rect class="icon-px p4" x="15.5" y="21.7" width="4.6" height="4.6" rx="1.1" fill="currentColor" fill-opacity="0.28"/>'
            '<rect class="icon-px p5" x="21.7" y="21.7" width="4.6" height="4.6" rx="1.1" fill="currentColor"/>'
            '<rect class="icon-px p6" x="27.9" y="21.7" width="4.6" height="4.6" rx="1.1" fill="currentColor"/>'
            '<rect class="icon-px p7" x="15.5" y="27.9" width="4.6" height="4.6" rx="1.1" fill="currentColor"/>'
            '<rect class="icon-px p8" x="21.7" y="27.9" width="4.6" height="4.6" rx="1.1" fill="currentColor" fill-opacity="0.28"/>'
            '<rect class="icon-px p9" x="27.9" y="27.9" width="4.6" height="4.6" rx="1.1" fill="currentColor"/>'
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
            '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#168655" '
            'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            '<circle cx="12" cy="12" r="10"/><path d="M8 14s1.5 2 4 2 4-2 4-2"/>'
            '<line x1="9" y1="9" x2="9.01" y2="9"/><line x1="15" y1="9" x2="15.01" y2="9"/></svg>'
        )
    if low == 'negative':
        return (
            '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#C53434" '
            'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            '<circle cx="12" cy="12" r="10"/><path d="M16 16s-1.5-2-4-2-4 2-4 2"/>'
            '<line x1="9" y1="9" x2="9.01" y2="9"/><line x1="15" y1="9" x2="15.01" y2="9"/></svg>'
        )
    return (
        '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#143DFF" '
        'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="12" cy="12" r="10"/><line x1="8" y1="15" x2="16" y2="15"/>'
        '<line x1="9" y1="9" x2="9.01" y2="9"/><line x1="15" y1="9" x2="15.01" y2="9"/></svg>'
    )
