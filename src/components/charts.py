import html

# 100% exact ground-truth confusion matrices from Module 5 notebook outputs & extra/digits_model.joblib
CONFUSION_MATRICES = {
    'ResNet101': {
        'labels': ['paper', 'rock', 'scissors'],
        'matrix': [
            [126, 0, 0],
            [0, 126, 0],
            [0, 0, 126],
        ],
    },
    'BERT': {
        'labels': ['negative', 'neutral', 'positive'],
        'matrix': [
            [123, 38, 5],
            [61, 514, 99],
            [3, 58, 1064],
        ],
    },
    'TabNet TL': {
        'labels': ['<=50K', '>50K'],
        'matrix': [
            [4133, 877],
            [297, 1279],
        ],
    },
    'TabNet Scratch': {
        'labels': ['<=50K', '>50K'],
        'matrix': [
            [4061, 949],
            [292, 1284],
        ],
    },
    'Digits (Extra)': {
        'labels': ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'],
        'matrix': [
            [36, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 32, 0, 1, 1, 0, 0, 0, 2, 0],
            [0, 0, 35, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 37, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 36, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 37, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 35, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 36, 0, 0],
            [0, 4, 0, 0, 0, 0, 0, 0, 31, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 35],
        ],
    },
}

# Exact epoch-by-epoch training & validation records from evidence/01..03_original_outputs.txt
TRAINING_CURVES = {
    'ResNet101': {
        'epochs': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        'train_acc': [0.8861, 0.9926, 0.9983, 0.9983, 0.9989, 0.9994, 1.0000, 1.0000, 1.0000, 1.0000],
        'val_acc': [0.9947, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000],
        'train_loss': [0.3099, 0.0373, 0.0153, 0.0137, 0.0073, 0.0059, 0.0037, 0.0022, 0.0020, 0.0017],
        'val_loss': [0.0378, 0.0121, 0.0111, 0.0065, 0.0085, 0.0012, 0.0011, 0.0007, 0.0007, 0.0006],
    },
    'BERT': {
        'epochs': [1, 2, 3],
        'train_acc': [0.7641, 0.9100, 0.9600],
        'val_acc': [0.8641, 0.8824, 0.8952],
        'train_loss': [0.5348, 0.2358, 0.1237],
        'val_loss': [0.3296, 0.3259, 0.3994],
    },
    'TabNet TL': {
        'epochs': [0, 5, 10, 15, 20],
        'train_acc': [0.7200, 0.8005, 0.8141, 0.8289, 0.8237],
        'val_acc': [0.7177, 0.7988, 0.8096, 0.8166, 0.8114],
        'train_loss': [0.5765, 0.3820, 0.3712, 0.3456, 0.3448],
        'val_loss': [0.5746, 0.3964, 0.3896, 0.3735, 0.3751],
    },
    'TabNet Scratch': {
        'epochs': [0, 5, 10, 15, 20, 25],
        'train_acc': [0.6761, 0.7993, 0.8210, 0.8299, 0.8315, 0.8224],
        'val_acc': [0.6752, 0.8006, 0.8148, 0.8231, 0.8243, 0.8078],
        'train_loss': [0.6208, 0.3932, 0.3618, 0.3462, 0.3351, 0.3479],
        'val_loss': [0.6177, 0.3973, 0.3768, 0.3632, 0.3576, 0.3750],
    },
}


def confusion_matrix_html(model_key: str) -> str:
    """Render a sleek, studio-grade HTML confusion matrix matching the ML Studio design system."""
    data = CONFUSION_MATRICES[model_key]
    labels = data['labels']
    matrix = data['matrix']
    n = len(labels)
    total = sum(sum(row) for row in matrix)
    compact = n >= 6

    col_headers = ''.join(
        f'<div class="cm-col-lbl">{html.escape(lbl)}</div>'
        for lbl in labels
    )

    rows_html = []
    for r_idx, row in enumerate(matrix):
        row_sum = sum(row) or 1
        cells_html = []
        for c_idx, val in enumerate(row):
            ratio = val / row_sum
            is_diag = r_idx == c_idx
            if is_diag and ratio >= 0.45:
                alpha = 0.72 + 0.28 * ratio
                bg = f'rgba(20, 61, 255, {alpha:.3f})'
                fg = '#FFFFFF'
                sub_fg = 'rgba(255, 255, 255, 0.78)'
                border = 'rgba(20, 61, 255, 0.9)'
            elif val > 0:
                alpha = min(0.32, 0.07 + ratio * 0.42)
                bg = f'rgba(20, 61, 255, {alpha:.3f})'
                fg = '#141414'
                sub_fg = '#525866'
                border = 'rgba(20, 61, 255, 0.18)'
            else:
                bg = '#F6F7F9'
                fg = '#9EA3AE'
                sub_fg = 'transparent'
                border = '#ECEEF2'

            if compact:
                cells_html.append(
                    f'<div class="cm-cell compact" style="background:{bg};color:{fg};border-color:{border}" '
                    f'title="Actual {html.escape(labels[r_idx])} → Predicted {html.escape(labels[c_idx])}: {val} ({ratio:.1%})">'
                    f'<strong>{val}</strong></div>'
                )
            else:
                pct_txt = f'{ratio * 100:.1f}%'
                cells_html.append(
                    f'<div class="cm-cell" style="background:{bg};color:{fg};border-color:{border}">'
                    f'<strong>{val:,}</strong>'
                    f'<small style="color:{sub_fg}">{pct_txt}</small>'
                    f'</div>'
                )

        rows_html.append(
            f'<div class="cm-row" style="grid-template-columns: minmax({42 if compact else 76}px, auto) repeat({n}, minmax(0, 1fr))">'
            f'<div class="cm-row-lbl">{html.escape(labels[r_idx])}</div>'
            f'{"".join(cells_html)}'
            f'</div>'
        )

    header_grid = f'grid-template-columns: minmax({42 if compact else 76}px, auto) repeat({n}, minmax(0, 1fr))'
    return (
        f'<div class="cm-studio-card {"is-compact" if compact else ""}">'
        f'<div class="cm-card-top">'
        f'<span class="cm-tag">CONFUSION MATRIX</span>'
        f'<span class="cm-meta">N = {total:,} TEST SAMPLES</span>'
        f'</div>'
        f'<div class="cm-pred-caption">Predicted class &rarr;</div>'
        f'<div class="cm-header-row" style="{header_grid}">'
        f'<div class="cm-corner">Actual &darr;</div>'
        f'{col_headers}'
        f'</div>'
        f'<div class="cm-body">{"".join(rows_html)}</div>'
        f'<div class="cm-legend">'
        f'<span><i class="lg-diag"></i>Diagonal (Correct)</span>'
        f'<span><i class="lg-off"></i>Off-diagonal (Misclassified)</span>'
        f'</div>'
        f'</div>'
    )


def _svg_line_panel(epochs: list[int], train_vals: list[float], val_vals: list[float], title: str, is_pct: bool) -> str:
    w, h = 380, 195
    pad_l, pad_r, pad_t, pad_b = 44, 16, 30, 30
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    all_v = train_vals + val_vals
    v_min = 0.0 if not is_pct else max(0.0, min(all_v) - 0.05)
    v_max = max(all_v) * 1.08 if not is_pct else 1.0
    if v_max <= v_min:
        v_max = v_min + 1.0

    def xy(idx: int, val: float) -> tuple[float, float]:
        x = pad_l + (idx / max(1, len(epochs) - 1)) * pw
        y = pad_t + (1.0 - (val - v_min) / (v_max - v_min)) * ph
        return x, y

    grids = []
    for step in range(4):
        frac = step / 3
        yv = v_min + frac * (v_max - v_min)
        y = pad_t + (1.0 - frac) * ph
        lbl = f'{yv * 100:.0f}%' if is_pct else f'{yv:.2f}'
        grids.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#ECEEF2" stroke-width="1"/>')
        grids.append(f'<text x="{pad_l - 7}" y="{y + 3.5:.1f}" text-anchor="end" font-size="10" fill="#8C8F96" font-family="IBM Plex Mono,monospace">{lbl}</text>')

    x_labels = []
    for i, ep in enumerate(epochs):
        if len(epochs) <= 6 or i in (0, len(epochs) // 2, len(epochs) - 1):
            x, _ = xy(i, v_min)
            x_labels.append(f'<text x="{x:.1f}" y="{h - 8}" text-anchor="middle" font-size="10" fill="#8C8F96" font-family="IBM Plex Mono,monospace">E{ep}</text>')

    tr_pts = ' '.join(f'{xy(i, v)[0]:.1f},{xy(i, v)[1]:.1f}' for i, v in enumerate(train_vals))
    va_pts = ' '.join(f'{xy(i, v)[0]:.1f},{xy(i, v)[1]:.1f}' for i, v in enumerate(val_vals))

    dots = []
    for i, v in enumerate(val_vals):
        cx, cy = xy(i, v)
        dots.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3" fill="#143DFF"/>')
    for i, v in enumerate(train_vals):
        cx, cy = xy(i, v)
        dots.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.4" fill="#141414"/>')

    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{html.escape(title)}">'
        f'<text x="{pad_l}" y="16" font-size="12" font-weight="700" fill="#141414" font-family="Manrope,sans-serif">{html.escape(title)}</text>'
        f'<circle cx="{w - 122}" cy="12" r="3.5" fill="#141414"/><text x="{w - 114}" y="15.5" font-size="10" fill="#686868" font-family="IBM Plex Mono,monospace">Train</text>'
        f'<circle cx="{w - 62}" cy="12" r="3.5" fill="#143DFF"/><text x="{w - 54}" y="15.5" font-size="10" fill="#143DFF" font-family="IBM Plex Mono,monospace">Val</text>'
        f'{"".join(grids)}{"".join(x_labels)}'
        f'<polyline fill="none" stroke="#141414" stroke-width="1.8" stroke-dasharray="3 3" points="{tr_pts}"/>'
        f'<polyline fill="none" stroke="#143DFF" stroke-width="2.2" points="{va_pts}"/>'
        f'{"".join(dots)}'
        f'</svg>'
    )


def training_curves_html(model_key: str) -> str:
    if model_key not in TRAINING_CURVES:
        return ''
    c = TRAINING_CURVES[model_key]
    acc_svg = _svg_line_panel(c['epochs'], c['train_acc'], c['val_acc'], 'Accuracy', is_pct=True)
    loss_svg = _svg_line_panel(c['epochs'], c['train_loss'], c['val_loss'], 'Loss', is_pct=False)
    return (
        f'<div class="studio-curves-grid">'
        f'<div class="studio-curve-card">{acc_svg}</div>'
        f'<div class="studio-curve-card">{loss_svg}</div>'
        f'</div>'
    )
