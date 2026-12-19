import base64
from functools import lru_cache
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parents[1] / 'assets'
ICONS_DIR = ASSETS_DIR / 'icons'
SAMPLES_DIR = ASSETS_DIR / 'samples'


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
    """Identia-inspired Voronoi & hexagonal architectural inference blueprint in ML Studio's electric-blue + charcoal palette."""
    return (
        '<svg class="hero-flow-svg" viewBox="0 0 500 280" width="100%" fill="none" '
        'xmlns="http://www.w3.org/2000/svg" aria-hidden="true" focusable="false">'
        '<defs>'
        '<linearGradient id="hfBlueWash" x1="0%" y1="100%" x2="100%" y2="0%">'
        '<stop offset="0%" stop-color="#143DFF" stop-opacity="0.14"/>'
        '<stop offset="52%" stop-color="#143DFF" stop-opacity="0.04"/>'
        '<stop offset="100%" stop-color="#FFFFFF" stop-opacity="0"/>'
        '</linearGradient>'
        '<radialGradient id="hfStageTint" cx="53%" cy="50%" r="46%">'
        '<stop offset="0%" stop-color="#143DFF" stop-opacity="0.16"/>'
        '<stop offset="65%" stop-color="#143DFF" stop-opacity="0.03"/>'
        '<stop offset="100%" stop-color="#143DFF" stop-opacity="0"/>'
        '</radialGradient>'
        '<pattern id="hfHexGrid" width="32" height="28" patternUnits="userSpaceOnUse">'
        '<path d="M16 0L32 7V21L16 28L0 21V7Z" fill="none" stroke="#141414" stroke-opacity="0.045" stroke-width="0.8"/>'
        '</pattern>'
        '</defs>'
        # Subtle architectural Voronoi / hexagonal cell dividers (Identia signature)
        '<rect x="4" y="4" width="492" height="272" rx="14" fill="url(#hfBlueWash)"/>'
        '<rect x="4" y="4" width="492" height="272" rx="14" fill="url(#hfHexGrid)"/>'
        '<ellipse class="hf-aura" cx="262" cy="140" rx="146" ry="104" fill="url(#hfStageTint)"/>'
        '<g stroke="#FFFFFF" stroke-width="2.2" stroke-opacity="0.82">'
        '<path d="M162 4 L198 112 L144 276"/>'
        '<path d="M198 112 L348 92 L496 146"/>'
        '<path d="M348 92 L390 4"/>'
        '<path d="M294 176 L362 276"/>'
        '</g>'
        # Fine outer orbital dashed enclosure (Identia 5-linked-attributes echo)
        '<rect x="26" y="20" width="448" height="240" rx="112" stroke="#141414" stroke-opacity="0.11" stroke-width="1" stroke-dasharray="3 4"/>'
        # Static hairline blueprint tracks
        '<g stroke="#CFD5E3" stroke-width="1.1">'
        '<path d="M140 62 C182 62 192 132 222 138"/>'
        '<line x1="140" y1="140" x2="222" y2="140"/>'
        '<path d="M140 218 C182 218 192 148 222 142"/>'
        '<path d="M302 136 C334 130 346 78 378 78"/>'
        '<line x1="302" y1="140" x2="378" y2="140"/>'
        '<path d="M302 144 C334 150 346 202 378 202"/>'
        '</g>'
        # Left modality nodes with Identia chamfered tag geometry
        '<g class="hf-inputs">'
        # 1. Image modality
        '<g class="hf-chip hf-chip-1">'
        '<path d="M26 42 H130 L140 62 L130 82 H26 L16 62 Z" fill="#FFFFFF" stroke="#D8DCE6" stroke-width="1.2" stroke-linejoin="round"/>'
        '<path d="M34 55h-2v2M46 55h2v2M34 69h-2v-2M46 69h2v-2" stroke="#141414" stroke-width="1.35" stroke-linecap="round"/>'
        '<circle cx="37.5" cy="59.5" r="1.5" fill="#143DFF"/>'
        '<path d="M34 66.5l3.5-3.5 2.5 2.3 2.1-2 3.2 3.2" stroke="#143DFF" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round"/>'
        '<text x="55" y="60" fill="#141414" font-family="IBM Plex Mono,monospace" font-size="9.5" font-weight="500" letter-spacing="0.06em">CITRA</text>'
        '<text x="55" y="71" fill="#5E626E" font-family="IBM Plex Mono,monospace" font-size="8" letter-spacing="0.03em">224×224 RGB</text>'
        '</g>'
        # 2. Text modality
        '<g class="hf-chip hf-chip-2">'
        '<path d="M26 120 H130 L140 140 L130 160 H26 L16 140 Z" fill="#FFFFFF" stroke="#D8DCE6" stroke-width="1.2" stroke-linejoin="round"/>'
        '<line x1="32" y1="134" x2="47" y2="134" stroke="#143DFF" stroke-width="1.9" stroke-linecap="round"/>'
        '<line x1="32" y1="140" x2="44" y2="140" stroke="#141414" stroke-width="1.6" stroke-linecap="round"/>'
        '<line x1="32" y1="146" x2="41" y2="146" stroke="#8C919E" stroke-width="1.6" stroke-linecap="round"/>'
        '<text x="55" y="138" fill="#141414" font-family="IBM Plex Mono,monospace" font-size="9.5" font-weight="500" letter-spacing="0.06em">TEKS</text>'
        '<text x="55" y="149" fill="#5E626E" font-family="IBM Plex Mono,monospace" font-size="8" letter-spacing="0.03em">128 TOKEN</text>'
        '</g>'
        # 3. Tabular modality
        '<g class="hf-chip hf-chip-3">'
        '<path d="M26 198 H130 L140 218 L130 238 H26 L16 218 Z" fill="#FFFFFF" stroke="#D8DCE6" stroke-width="1.2" stroke-linejoin="round"/>'
        '<rect x="31" y="209" width="17" height="18" rx="2.5" stroke="#141414" stroke-width="1.3"/>'
        '<rect x="33.5" y="216" width="4.5" height="8.5" rx="1" fill="#143DFF"/>'
        '<rect x="40.5" y="219" width="4.5" height="5.5" rx="1" fill="#141414" fill-opacity="0.72"/>'
        '<text x="55" y="216" fill="#141414" font-family="IBM Plex Mono,monospace" font-size="9.5" font-weight="500" letter-spacing="0.06em">TABEL</text>'
        '<text x="55" y="227" fill="#5E626E" font-family="IBM Plex Mono,monospace" font-size="8" letter-spacing="0.03em">12 FITUR</text>'
        '</g>'
        '</g>'
        # Electric-blue one-shot signal paths
        '<g class="hf-paths" stroke="#143DFF" stroke-width="1.8" stroke-linecap="round">'
        '<path class="hf-path hf-path-1" d="M140 62 C182 62 192 132 222 138" pathLength="100"/>'
        '<path class="hf-path hf-path-2" d="M140 140 L222 140" pathLength="100"/>'
        '<path class="hf-path hf-path-3" d="M140 218 C182 218 192 148 222 142" pathLength="100"/>'
        '</g>'
        # Signal pulse dots
        '<circle class="hf-pulse hf-pulse-1" cx="140" cy="62" r="3.4" fill="#143DFF"/>'
        '<circle class="hf-pulse hf-pulse-2" cx="140" cy="140" r="3.6" fill="#143DFF"/>'
        '<circle class="hf-pulse hf-pulse-3" cx="140" cy="218" r="3.4" fill="#143DFF"/>'
        # One-shot ripple ring expanding from central dark hexagonal hub
        '<path class="hf-ripple" d="M262 92 L304 116 V164 L262 188 L220 164 V116 Z" '
        'fill="none" stroke="#143DFF" stroke-width="1.5" stroke-linejoin="round"/>'
        # Central architectural hexagonal hub (dark ink + electric blue core, echoing Identia dark graph hub)
        '<g class="hf-hex-node">'
        '<path class="hf-hex-halo" d="M262 86 L309 113 V167 L262 194 L215 167 V113 Z" '
        'fill="#FFFFFF" fill-opacity="0.72" stroke="#143DFF" stroke-opacity="0.28" stroke-width="1.15" stroke-linejoin="round"/>'
        '<path class="hf-hex-outer" d="M262 96 L300 118 V162 L262 184 L224 162 V118 Z" '
        'fill="#141414" stroke="#141414" stroke-width="1.5" stroke-linejoin="round"/>'
        '<path class="hf-hex-inner" d="M262 110 L287 124.5 V155.5 L262 170 L237 155.5 V124.5 Z" '
        'fill="#143DFF" fill-opacity="0.22" stroke="#5A7BFF" stroke-width="1.2" stroke-linejoin="round"/>'
        '<g class="hf-hex-vertices">'
        '<circle cx="262" cy="96" r="2.2" fill="#143DFF"/>'
        '<circle cx="300" cy="118" r="2.2" fill="#143DFF"/>'
        '<circle cx="300" cy="162" r="2.2" fill="#143DFF"/>'
        '<circle cx="262" cy="184" r="2.2" fill="#143DFF"/>'
        '<circle cx="224" cy="162" r="2.2" fill="#143DFF"/>'
        '<circle cx="224" cy="118" r="2.2" fill="#143DFF"/>'
        '</g>'
        '<text x="262" y="144" text-anchor="middle" fill="#FFFFFF" font-family="IBM Plex Mono,monospace" font-size="11.5" font-weight="500" letter-spacing="0.08em">ML</text>'
        '</g>'
        # Chamfered hub caption underneath
        '<path d="M225 204 H299 L306 214 L299 224 H225 L218 214 Z" fill="#FFFFFF" stroke="#D8DCE6" stroke-width="1"/>'
        '<text x="262" y="217" text-anchor="middle" fill="#141414" font-family="IBM Plex Mono,monospace" font-size="8.5" font-weight="500" letter-spacing="0.09em">4 MODEL AKTIF</text>'
        # Right output tracks (clean geometric rank cards, zero prediction numbers)
        '<g class="hf-outputs">'
        '<g class="hf-out-row hf-out-1">'
        '<path d="M302 136 C334 130 346 78 378 78" stroke="#143DFF" stroke-width="1.75" stroke-linecap="round"/>'
        '<rect x="378" y="59" width="102" height="38" rx="9" fill="#FFFFFF" stroke="#143DFF" stroke-opacity="0.4" stroke-width="1.25"/>'
        '<rect x="389" y="71" width="14" height="14" rx="4" fill="#143DFF"/>'
        '<path d="M393 78.2l2 2 4-4.2" stroke="#FFFFFF" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'
        '<rect class="hf-out-bar" x="410" y="73" width="56" height="4.5" rx="2.25" fill="#143DFF"/>'
        '<rect x="410" y="81" width="34" height="3.5" rx="1.75" fill="#DCE2F4"/>'
        '</g>'
        '<g class="hf-out-row hf-out-2">'
        '<path d="M302 140 L378 140" stroke="#143DFF" stroke-width="1.5" stroke-linecap="round" stroke-opacity="0.55"/>'
        '<rect x="378" y="121" width="102" height="38" rx="9" fill="#FFFFFF" stroke="#DFE3EC" stroke-width="1.15"/>'
        '<rect x="389" y="133" width="14" height="14" rx="4" fill="#F3F4F6" stroke="#D2D6E0" stroke-width="1"/>'
        '<rect class="hf-out-bar" x="410" y="135" width="36" height="4.5" rx="2.25" fill="#5E626E" fill-opacity="0.65"/>'
        '<rect x="410" y="143" width="22" height="3.5" rx="1.75" fill="#E8EBF2"/>'
        '</g>'
        '<g class="hf-out-row hf-out-3">'
        '<path d="M302 144 C334 150 346 202 378 202" stroke="#143DFF" stroke-width="1.4" stroke-linecap="round" stroke-opacity="0.38"/>'
        '<rect x="378" y="183" width="102" height="38" rx="9" fill="#FFFFFF" stroke="#DFE3EC" stroke-width="1.15"/>'
        '<rect x="389" y="195" width="14" height="14" rx="4" fill="#F3F4F6" stroke="#DCE0E8" stroke-width="1"/>'
        '<rect class="hf-out-bar" x="410" y="197" width="20" height="4.5" rx="2.25" fill="#B9C0CE"/>'
        '<rect x="410" y="205" width="14" height="3.5" rx="1.75" fill="#ECEEF3"/>'
        '</g>'
        '</g>'
        '</svg>'
    )


def blueprint_modality_svg(kind: str) -> str:
    """Identia 'Who we serve' style fine-line geometric blueprint SVG (solid + dashed lines, interactive on hover)."""
    if kind == 'image':
        # Nested architectural hexagons (echoing Identia [1] nested hexagons) + vision crop corners
        body = (
            '<path class="bp-dash" d="M60 14 L100 37 V83 L60 106 L20 83 V37 Z" stroke="currentColor" stroke-width="1.05" stroke-dasharray="3 3" stroke-opacity="0.45"/>'
            '<path class="bp-solid bp-ring-1" d="M60 32 L88 48.5 V85 L60 101 L32 85 V48.5 Z" stroke="currentColor" stroke-width="1.2" stroke-linejoin="round"/>'
            '<path class="bp-solid bp-ring-2" d="M60 50 L77 60 V86 L60 96 L43 86 V60 Z" stroke="currentColor" stroke-width="1.2" stroke-linejoin="round"/>'
            '<path class="bp-accent" d="M60 66 L69 71.5 V86.5 L60 92 L51 86.5 V71.5 Z" stroke="#143DFF" stroke-width="1.35" stroke-linejoin="round"/>'
        )
    elif kind == 'text':
        # Concentric signal arcs + dashed wedge (echoing Identia [3] concentric arcs)
        body = (
            '<path class="bp-solid bp-ring-1" d="M31 84 A38 38 0 1 1 89 84" stroke="currentColor" stroke-width="1.2" stroke-linecap="round"/>'
            '<path class="bp-solid bp-ring-2" d="M40 76 A26 26 0 1 1 80 76" stroke="currentColor" stroke-width="1.2" stroke-linecap="round"/>'
            '<path class="bp-accent" d="M49 68 A14 14 0 1 1 71 68" stroke="#143DFF" stroke-width="1.35" stroke-linecap="round"/>'
            '<path class="bp-solid" d="M31 84 L60 58 L89 84" stroke="currentColor" stroke-width="1.15" stroke-linejoin="round"/>'
            '<path class="bp-dash" d="M31 84 A38 38 0 0 0 89 84" stroke="currentColor" stroke-width="1.05" stroke-dasharray="3 3" stroke-opacity="0.45"/>'
        )
    elif kind == 'tabular':
        # Five stepped hexagonal-top feature bars (echoing Identia [2] vertical architectural bars)
        body = (
            '<path class="bp-solid bp-bar-1" d="M22 94 V50 L28 45 L34 50 V94 L28 99 Z" stroke="currentColor" stroke-width="1.15" stroke-linejoin="round"/>'
            '<path class="bp-solid bp-bar-2" d="M38 94 V34 L44 29 L50 34 V94 L44 99 Z" stroke="currentColor" stroke-width="1.15" stroke-linejoin="round"/>'
            '<path class="bp-dash" d="M54 78 V46 L60 41 L66 46 V78" stroke="currentColor" stroke-width="1.05" stroke-dasharray="3 3" stroke-opacity="0.5"/>'
            '<path class="bp-accent bp-bar-3" d="M54 94 V68 L60 63 L66 68 V94 L60 99 Z" stroke="#143DFF" stroke-width="1.35" stroke-linejoin="round"/>'
            '<path class="bp-solid bp-bar-4" d="M70 94 V24 L76 19 L82 24 V94 L76 99 Z" stroke="currentColor" stroke-width="1.15" stroke-linejoin="round"/>'
            '<path class="bp-solid bp-bar-5" d="M86 94 V54 L92 49 L98 54 V94 L92 99 Z" stroke="currentColor" stroke-width="1.15" stroke-linejoin="round"/>'
        )
    else:
        # Intersecting solid & dashed hexagons + 8x8 pixel core (echoing Identia [4] intersecting hexagons)
        body = (
            '<path class="bp-solid bp-ring-1" d="M46 24 L72 39 V69 L46 84 L20 69 V39 Z" stroke="currentColor" stroke-width="1.2" stroke-linejoin="round"/>'
            '<path class="bp-dash bp-ring-2" d="M74 42 L100 57 V87 L74 102 L48 87 V57 Z" stroke="currentColor" stroke-width="1.1" stroke-dasharray="3 3" stroke-opacity="0.55" stroke-linejoin="round"/>'
            '<rect class="bp-accent" x="54" y="55" width="12" height="12" rx="2" stroke="#143DFF" stroke-width="1.35"/>'
            '<circle class="bp-accent" cx="60" cy="61" r="2.2" fill="#143DFF"/>'
        )
    return (
        f'<svg class="bp-svg bp-{kind}" width="112" height="106" viewBox="0 0 120 116" fill="none" '
        f'xmlns="http://www.w3.org/2000/svg" aria-hidden="true" focusable="false">{body}</svg>'
    )


def hex_index_badge_svg(num: str) -> str:
    """Identia 'Who we serve' numbered hexagonal index badge."""
    return (
        f'<span class="hex-num-badge" aria-hidden="true">'
        f'<svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">'
        f'<path d="M12 1.8 L20.8 6.9 V17.1 L12 22.2 L3.2 17.1 V6.9 Z" stroke="currentColor" stroke-width="1.25" stroke-linejoin="round"/>'
        f'<text x="12" y="15.3" text-anchor="middle" fill="currentColor" font-family="IBM Plex Mono,monospace" font-size="10" font-weight="500">{num}</text>'
        f'</svg></span>'
    )


def dark_orbital_graph_svg() -> str:
    """Identia '5 Linked Attributes' inspired dark-ink orbital graph connecting ML Studio's 4 real models."""
    return (
        '<svg class="dark-orbital-svg" viewBox="0 0 920 310" width="100%" fill="none" '
        'xmlns="http://www.w3.org/2000/svg" aria-hidden="true" focusable="false">'
        '<defs>'
        '<linearGradient id="orbRim" x1="0%" y1="0%" x2="0%" y2="100%">'
        '<stop offset="0%" stop-color="#FFFFFF" stop-opacity="0.14"/>'
        '<stop offset="68%" stop-color="#143DFF" stop-opacity="0.28"/>'
        '<stop offset="100%" stop-color="#3B63FF" stop-opacity="0.95"/>'
        '</linearGradient>'
        '<radialGradient id="orbCoreGlow" cx="50%" cy="50%" r="50%">'
        '<stop offset="0%" stop-color="#143DFF" stop-opacity="0.34"/>'
        '<stop offset="65%" stop-color="#143DFF" stop-opacity="0.08"/>'
        '<stop offset="100%" stop-color="#143DFF" stop-opacity="0"/>'
        '</radialGradient>'
        '</defs>'
        # Outer stadium dashed orbit + luminous electric-blue bottom rim (Identia signature)
        '<rect x="66" y="24" width="788" height="262" rx="131" stroke="#FFFFFF" stroke-opacity="0.16" stroke-width="1" stroke-dasharray="4 5"/>'
        '<path d="M197 286 H723 A131 131 0 0 0 854 155" stroke="url(#orbRim)" stroke-width="1.7" stroke-linecap="round"/>'
        '<path d="M197 286 A131 131 0 0 1 66 155" stroke="url(#orbRim)" stroke-width="1.7" stroke-linecap="round"/>'
        # Top chamfered pill on orbit rim
        '<path d="M388 12 H532 L542 24 L532 36 H388 L378 24 Z" fill="#FFFFFF"/>'
        '<text x="460" y="27.5" text-anchor="middle" fill="#141414" font-family="IBM Plex Mono,monospace" font-size="10" font-weight="500" letter-spacing="0.09em">4 PIPELINE TERHUBUNG</text>'
        # Ambient center halo
        '<ellipse cx="460" cy="155" rx="150" ry="102" fill="url(#orbCoreGlow)"/>'
        # Connecting crisp hairlines from center hub to 4 attribute nodes
        '<g class="orb-links" stroke="#FFFFFF" stroke-opacity="0.72" stroke-width="1.15">'
        '<line class="orb-line orb-l1" x1="414" y1="128" x2="296" y2="86" pathLength="100"/>'
        '<line class="orb-line orb-l2" x1="410" y1="168" x2="256" y2="206" pathLength="100"/>'
        '<line class="orb-line orb-l3" x1="506" y1="128" x2="626" y2="92" pathLength="100"/>'
        '<line class="orb-line orb-l4" x1="508" y1="170" x2="652" y2="212" pathLength="100"/>'
        '</g>'
        # Subtle secondary constellation nodes
        '<g stroke="#FFFFFF" stroke-opacity="0.18" stroke-dasharray="3 3" stroke-width="1">'
        '<line x1="296" y1="86" x2="152" y2="112"/>'
        '<line x1="626" y1="92" x2="778" y2="148"/>'
        '<line x1="652" y1="212" x2="778" y2="148"/>'
        '</g>'
        '<path d="M778 134 L790 141 V155 L778 162 L766 155 V141 Z" fill="#1B1D24" stroke="#FFFFFF" stroke-opacity="0.24" stroke-width="1"/>'
        '<circle cx="778" cy="148" r="3" fill="#5A7BFF" fill-opacity="0.6"/>'
        '<path d="M152 98 L164 105 V119 L152 126 L140 119 V105 Z" fill="#1B1D24" stroke="#FFFFFF" stroke-opacity="0.24" stroke-width="1"/>'
        '<circle cx="152" cy="112" r="3" fill="#5A7BFF" fill-opacity="0.6"/>'
        # Node 1 (Top-left): RESNET101
        '<g class="orb-node orb-n1">'
        '<path d="M150 72 H310 L318 86 L310 100 H150 L142 86 Z" fill="#181A20" stroke="#FFFFFF" stroke-opacity="0.34" stroke-width="1"/>'
        '<path d="M152 74 L164 81 V91 L152 98 L140 91 V81 Z" fill="#FFFFFF"/>'
        '<circle cx="152" cy="86" r="2.6" fill="#143DFF"/>'
        '<text x="174" y="89.5" fill="#FFFFFF" font-family="IBM Plex Mono,monospace" font-size="10" letter-spacing="0.05em">CITRA · RESNET101</text>'
        '</g>'
        # Node 2 (Bottom-left): BERT
        '<g class="orb-node orb-n2">'
        '<path d="M106 192 H262 L270 206 L262 220 H106 L98 206 Z" fill="#181A20" stroke="#FFFFFF" stroke-opacity="0.34" stroke-width="1"/>'
        '<path d="M260 194 L272 201 V211 L260 218 L248 211 V201 Z" fill="#FFFFFF"/>'
        '<circle cx="260" cy="206" r="2.6" fill="#143DFF"/>'
        '<text x="116" y="209.5" fill="#FFFFFF" font-family="IBM Plex Mono,monospace" font-size="10" letter-spacing="0.05em">TEKS · BERT 128T</text>'
        '</g>'
        # Node 3 (Top-right): TABNET
        '<g class="orb-node orb-n3">'
        '<path d="M624 78 H770 L778 92 L770 106 H624 L616 92 Z" fill="#181A20" stroke="#FFFFFF" stroke-opacity="0.34" stroke-width="1"/>'
        '<path d="M626 80 L638 87 V97 L626 104 L614 97 V87 Z" fill="#FFFFFF"/>'
        '<circle cx="626" cy="92" r="2.6" fill="#143DFF"/>'
        '<text x="647" y="95.5" fill="#FFFFFF" font-family="IBM Plex Mono,monospace" font-size="10" letter-spacing="0.05em">TABEL · TABNET ×2</text>'
        '</g>'
        # Node 4 (Bottom-right): DIGITS
        '<g class="orb-node orb-n4">'
        '<path d="M650 198 H798 L806 212 L798 226 H650 L642 212 Z" fill="#181A20" stroke="#FFFFFF" stroke-opacity="0.34" stroke-width="1"/>'
        '<path d="M652 200 L664 207 V217 L652 224 L640 217 V207 Z" fill="#FFFFFF"/>'
        '<circle cx="652" cy="212" r="2.6" fill="#143DFF"/>'
        '<text x="673" y="215.5" fill="#FFFFFF" font-family="IBM Plex Mono,monospace" font-size="10" letter-spacing="0.05em">ANGKA · DIGITS 8×8</text>'
        '</g>'
        # Central hexagonal core hub (crisp white border + electric blue inner hex)
        '<g class="orb-hub">'
        '<path d="M460 102 L506 128.5 V181.5 L460 208 L414 181.5 V128.5 Z" fill="#14161D" stroke="#FFFFFF" stroke-width="2" stroke-linejoin="round"/>'
        '<path d="M460 116 L494 135.5 V174.5 L460 194 L426 174.5 V135.5 Z" fill="#143DFF" fill-opacity="0.22" stroke="#5A7BFF" stroke-width="1.25" stroke-linejoin="round"/>'
        '<text x="460" y="159" text-anchor="middle" fill="#FFFFFF" font-family="Manrope,sans-serif" font-size="17" font-weight="600" letter-spacing="0.08em">ML</text>'
        '</g>'
        # Central label badge underneath hub
        '<path d="M412 220 H508 L516 232 L508 244 H412 L404 232 Z" fill="#181A20" stroke="#FFFFFF" stroke-opacity="0.45" stroke-width="1"/>'
        '<text x="460" y="235.5" text-anchor="middle" fill="#FFFFFF" font-family="IBM Plex Mono,monospace" font-size="9.5" letter-spacing="0.1em">ML STUDIO UMM</text>'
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
