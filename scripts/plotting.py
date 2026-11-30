"""Small SVG chart helpers. No plotting dependency: the repo ships
with NumPy only, so figures are drawn as plain SVG."""

import math


def _nice_ticks(lo, hi, count=5):
    step_raw = (hi - lo) / max(count - 1, 1)
    mag = 10 ** math.floor(math.log10(step_raw)) if step_raw > 0 else 1
    for mult in (1, 2, 2.5, 5, 10):
        if mult * mag >= step_raw:
            step = mult * mag
            break
    else:
        step = 10 * mag
    start = math.ceil(lo / step) * step
    ticks = []
    v = start
    while v <= hi + 1e-9:
        ticks.append(round(v, 6))
        v += step
    return ticks


def _fmt(v):
    if v == int(v):
        return str(int(v))
    return f"{v:.2f}".rstrip("0").rstrip(".")


def line_chart(width, height, series, x_label, y_label, title,
               y_ticks=None, x_ticks=None):
    """Render an SVG line chart.

    series: list of dicts with keys:
      xs, ys: sequences of numbers
      color: stroke color
      label: legend text
      kind: "line", "points", or "band" (band needs ys_hi and ys_lo)
      width: stroke width (default 2)
      dash: SVG dash pattern or None
    """
    margin = {"l": 64, "r": 16, "t": 34, "b": 44}
    plot_w = width - margin["l"] - margin["r"]
    plot_h = height - margin["t"] - margin["b"]
    all_x = [x for s in series for x in s["xs"]]
    all_y = []
    for s in series:
        all_y.extend(s["ys"])
        if s.get("kind") == "band":
            all_y.extend(s["ys_hi"])
            all_y.extend(s["ys_lo"])
    x_lo, x_hi = min(all_x), max(all_x)
    y_lo, y_hi = min(all_y), max(all_y)
    if y_hi - y_lo < 1e-9:
        y_hi = y_lo + 1.0
    pad = (y_hi - y_lo) * 0.08
    y_lo -= pad
    y_hi += pad
    x_pad = (x_hi - x_lo) * 0.02
    x_lo -= x_pad
    x_hi += x_pad

    def sx(x):
        return margin["l"] + (x - x_lo) / (x_hi - x_lo) * plot_w

    def sy(y):
        return margin["t"] + plot_h - (y - y_lo) / (y_hi - y_lo) * plot_h

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
             f'height="{height}" viewBox="0 0 {width} {height}" role="img">']
    parts.append(f'<rect x="0" y="0" width="{width}" height="{height}" '
                 f'fill="#ffffff"/>')
    parts.append(f'<text x="{width / 2}" y="20" text-anchor="middle" '
                 f'font-family="sans-serif" font-size="14" '
                 f'font-weight="bold" fill="#222">{title}</text>')
    yticks = y_ticks if y_ticks is not None else _nice_ticks(y_lo, y_hi)
    xticks = x_ticks if x_ticks is not None else _nice_ticks(x_lo, x_hi)
    for t in yticks:
        y = sy(t)
        parts.append(f'<line x1="{margin["l"]}" y1="{y:.1f}" '
                     f'x2="{width - margin["r"]}" y2="{y:.1f}" '
                     f'stroke="#e0e0e0" stroke-width="1"/>')
        parts.append(f'<text x="{margin["l"] - 6}" y="{y + 4:.1f}" '
                     f'text-anchor="end" font-family="sans-serif" '
                     f'font-size="11" fill="#555">{_fmt(t)}</text>')
    for t in xticks:
        x = sx(t)
        parts.append(f'<line x1="{x:.1f}" y1="{margin["t"]}" '
                     f'x2="{x:.1f}" y2="{height - margin["b"]}" '
                     f'stroke="#e0e0e0" stroke-width="1"/>')
        parts.append(f'<text x="{x:.1f}" y="{height - margin["b"] + 16}" '
                     f'text-anchor="middle" font-family="sans-serif" '
                     f'font-size="11" fill="#555">{_fmt(t)}</text>')
    parts.append(f'<text x="{width / 2}" y="{height - 6}" '
                 f'text-anchor="middle" font-family="sans-serif" '
                 f'font-size="12" fill="#333">{x_label}</text>')
    parts.append(f'<text x="14" y="{height / 2}" text-anchor="middle" '
                 f'font-family="sans-serif" font-size="12" fill="#333" '
                 f'transform="rotate(-90 14 {height / 2})">{y_label}</text>')
    for s in series:
        color = s.get("color", "#1f77b4")
        w = s.get("width", 2)
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        if s.get("kind") == "band":
            pts_top = " ".join(
                f"{sx(x):.1f},{sy(y):.1f}"
                for x, y in zip(s["xs"], s["ys_hi"])
            )
            pts_bot = " ".join(
                f"{sx(x):.1f},{sy(y):.1f}"
                for x, y in reversed(list(zip(s["xs"], s["ys_lo"])))
            )
            parts.append(f'<polygon points="{pts_top} {pts_bot}" '
                         f'fill="{color}" fill-opacity="0.18" '
                         f'stroke="none"/>')
            pts = " ".join(
                f"{sx(x):.1f},{sy(y):.1f}"
                for x, y in zip(s["xs"], s["ys"])
            )
            parts.append(f'<polyline points="{pts}" fill="none" '
                         f'stroke="{color}" stroke-width="{w}"{dash}/>')
        elif s.get("kind") == "points":
            for x, y in zip(s["xs"], s["ys"]):
                parts.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" '
                             f'r="3.5" fill="{color}"/>')
        else:
            pts = " ".join(
                f"{sx(x):.1f},{sy(y):.1f}"
                for x, y in zip(s["xs"], s["ys"])
            )
            parts.append(f'<polyline points="{pts}" fill="none" '
                         f'stroke="{color}" stroke-width="{w}"{dash}/>')
    legend_x = margin["l"] + 8
    legend_y = margin["t"] + 8
    for i, s in enumerate(series):
        if not s.get("label"):
            continue
        y = legend_y + i * 16
        color = s.get("color", "#1f77b4")
        if s.get("kind") == "points":
            parts.append(f'<circle cx="{legend_x + 6}" cy="{y - 4}" r="3.5" '
                         f'fill="{color}"/>')
        else:
            parts.append(f'<line x1="{legend_x}" y1="{y - 4}" '
                         f'x2="{legend_x + 12}" y2="{y - 4}" '
                         f'stroke="{color}" stroke-width="2"/>')
        parts.append(f'<text x="{legend_x + 18}" y="{y}" '
                     f'font-family="sans-serif" font-size="11" '
                     f'fill="#333">{s["label"]}</text>')
    parts.append("</svg>")
    return "\n".join(parts)
