"""Inline SVG charts for the report. Colors come from CSS variables, so the
charts follow the page's light and dark themes."""

from __future__ import annotations

import html
import json
import math

import numpy as np
import pandas as pd

W = 760


def esc(text) -> str:
    return html.escape(str(text))


def ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    span = hi - lo
    if span <= 0:
        return [lo]
    raw = span / count
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    start = math.ceil(lo / step) * step
    return [round(start + i * step, 10) for i in range(int((hi - start) / step + 1e-9) + 1)]


def legend(items: list[tuple[str, str]], dashed: tuple[str, ...] = ()) -> str:
    keys = "".join(
        f'<span class="key"><i class="{"dashed" if name in dashed else ""}" style="--c:var({c})"></i>{esc(name)}</span>'
        for name, c in items
    )
    return f'<div class="legend-row">{keys}</div>'


def line_chart(series: dict[str, tuple[pd.Series, str]], chart_id: str, fmt, x_label=None, height: int = 280,
               baseline: float | None = None, dashed: tuple[str, ...] = (), band: tuple[pd.Series, pd.Series, str] | None = None,
               hover_label=None, end_labels: bool = True, by_date: bool = False, markers: tuple[str, ...] = ()) -> str:
    """Lines over a shared index, with a hover crosshair and, unless
    end_labels is off, the last value at each line's end. x_label(value)
    gives the axis label for an index value, or None to leave it out. band
    is an optional (low, high, color) area. With by_date, points sit at
    their dates rather than evenly spaced, and series named in markers
    get a dot at every point."""
    pad_l, pad_r, pad_t, pad_b = 56, 110, 16, 32
    index = next(iter(series.values()))[0].index
    values = {k: v.reindex(index).to_numpy(dtype=float) for k, (v, _) in series.items()}
    colors = {k: c for k, (_, c) in series.items()}
    every = np.concatenate(list(values.values()) + ([band[0].to_numpy(float), band[1].to_numpy(float)] if band else []))
    lo, hi = float(np.nanmin(every)), float(np.nanmax(every))
    if baseline is not None:
        lo, hi = min(lo, baseline), max(hi, baseline)
    pad = (hi - lo) * 0.08 or 1.0
    lo, hi = lo - pad, hi + pad
    plot_w, plot_h = W - pad_l - pad_r, height - pad_t - pad_b
    n = len(index)

    if by_date:
        span = max((index[-1] - index[0]).days, 1)
        where = [pad_l + plot_w * (d - index[0]).days / span for d in index]
    else:
        where = [pad_l + plot_w * i / max(n - 1, 1) for i in range(n)]

    def x(i):
        return where[i]

    def y(v):
        return pad_t + plot_h * (1 - (v - lo) / (hi - lo))

    parts = [f'<svg viewBox="0 0 {W} {height}" class="chart" role="img" id="{chart_id}">']
    for t in ticks(lo, hi):
        parts.append(f'<line x1="{pad_l}" x2="{pad_l + plot_w}" y1="{y(t):.1f}" y2="{y(t):.1f}" class="grid"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{y(t) + 4:.1f}" class="axis" text-anchor="end">{esc(fmt(t))}</text>')
    for i, d in enumerate(index):
        label = x_label(d) if x_label else None
        if label:
            parts.append(f'<text x="{x(i):.1f}" y="{height - 10}" class="axis" text-anchor="middle">{esc(label)}</text>')
    if band is not None:
        low, high, color = band
        top = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(high.reindex(index)) if not math.isnan(v))
        bottom = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in reversed(list(enumerate(low.reindex(index)))) if not math.isnan(v))
        parts.append(f'<polygon points="{top} {bottom}" class="band" style="fill:var({color})"/>')
    if baseline is not None:
        parts.append(f'<line x1="{pad_l}" x2="{pad_l + plot_w}" y1="{y(baseline):.1f}" y2="{y(baseline):.1f}" class="baseline"/>')
    ends = []
    for name, v in values.items():
        points = " ".join(f"{x(i):.1f},{y(val):.1f}" for i, val in enumerate(v) if not math.isnan(val))
        dash = ' stroke-dasharray="5 4"' if name in dashed else ""
        parts.append(f'<polyline points="{points}" class="line" style="stroke:var({colors[name]})"{dash}/>')
        if name in markers:
            parts += [f'<circle cx="{x(i):.1f}" cy="{y(val):.1f}" r="3.5" class="dot" style="fill:var({colors[name]})"/>'
                      for i, val in enumerate(v) if not math.isnan(val)]
        last = next((i for i in range(n - 1, -1, -1) if not math.isnan(v[i])), None)
        if last is not None and name not in dashed and end_labels:
            ends.append([y(v[last]), name, v[last], last])
    ends.sort()
    for k in range(1, len(ends)):
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 14)
    # a label pushed off its line gets a leader back to the line's end
    nudged = any(yy > y(val) + 0.5 for yy, _, val, _ in ends)
    for yy, name, val, i in ends:
        parts.append(f'<circle cx="{x(i):.1f}" cy="{y(val):.1f}" r="4" class="dot" style="fill:var({colors[name]})"/>')
        if nudged:
            parts.append(f'<polyline points="{x(i) + 6:.1f},{y(val):.1f} {x(n - 1) + 10:.1f},{yy:.1f} {x(n - 1) + 13:.1f},{yy:.1f}" class="leader" style="stroke:var({colors[name]})"/>')
        parts.append(f'<text x="{x(n - 1) + (16 if nudged else 8):.1f}" y="{yy + 4:.1f}" class="direct">{esc(fmt(val))}</text>')
    payload = {
        "x0": pad_l, "w": plot_w, "xs": [round(v, 1) for v in where],
        "dates": [hover_label(d) if hover_label else str(d) for d in index],
        "series": [{"name": k, "color": colors[k], "values": ["" if math.isnan(val) else fmt(val) for val in v]} for k, v in values.items()],
    }
    parts.append(f'<line class="crosshair" x1="0" x2="0" y1="{pad_t}" y2="{pad_t + plot_h}" visibility="hidden"/>')
    parts.append(f'<rect class="hit" x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" data-line=\'{esc(json.dumps(payload))}\'/>')
    parts.append("</svg>")
    return "\n".join(parts)


def waterfall(steps: list[tuple[str, float]], total_label: str, chart_id: str, fmt, neutral_first: bool = False) -> str:
    """Horizontal floating bars: each step starts where the last one ended,
    and a final bar shows the total. With neutral_first, the first bar is a
    starting level and is drawn like the total."""
    left, right, row_h, top_pad = 190, 90, 30, 16
    running, spans = 0.0, []
    for name, value in steps:
        spans.append((name, running, running + value, value))
        running += value
    spans.append((total_label, 0.0, running, running))
    lo = min(0.0, *(min(a, b) for _, a, b, _ in spans))
    hi = max(0.0, *(max(a, b) for _, a, b, _ in spans))
    pad = (hi - lo) * 0.08 or 0.01
    lo, hi = lo - pad, hi + pad
    plot_w = W - left - right
    height = top_pad + row_h * len(spans) + 28

    def x(v):
        return left + plot_w * (v - lo) / (hi - lo)

    parts = [f'<svg viewBox="0 0 {W} {height}" class="chart" role="img" id="{chart_id}">']
    for t in ticks(lo, hi, 6):
        parts.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top_pad}" y2="{height - 24}" class="grid"/>')
        parts.append(f'<text x="{x(t):.1f}" y="{height - 8}" class="axis" text-anchor="middle">{esc(fmt(t))}</text>')
    for i, (name, a, b, value) in enumerate(spans):
        top = top_pad + i * row_h + 6
        bar_h = row_h - 12
        x0, x1 = sorted((x(a), x(b)))
        is_total = i == len(spans) - 1
        color = "--ink-2" if is_total or (neutral_first and i == 0) else ("--pos" if value >= 0 else "--neg")
        parts.append(f'<text x="{left - 10}" y="{top + bar_h / 2 + 4:.1f}" class="axis" text-anchor="end">{esc(name)}</text>')
        parts.append(f'<rect x="{x0:.1f}" y="{top}" width="{max(x1 - x0, 1.5):.1f}" height="{bar_h}" rx="3" style="fill:var({color})" data-tip="{esc(name)}: {esc(fmt(value))}"/>')
        parts.append(f'<text x="{x1 + 6:.1f}" y="{top + bar_h / 2 + 4:.1f}" class="value">{esc(fmt(value))}</text>')
        if not is_total:
            parts.append(f'<line x1="{x(b):.1f}" x2="{x(b):.1f}" y1="{top + bar_h}" y2="{top + row_h + 6}" class="step"/>')
    parts.append(f'<line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{top_pad}" y2="{height - 24}" class="baseline"/>')
    parts.append("</svg>")
    return "\n".join(parts)


def column_chart(frame: pd.DataFrame, colors: dict[str, str], chart_id: str, fmt, height: int = 260) -> str:
    """Vertical bars side by side for each row of `frame` (one bar per column)."""
    pad_l, pad_r, pad_t, pad_b = 56, 16, 16, 32
    lo, hi = min(0.0, float(np.nanmin(frame.to_numpy()))), max(0.0, float(np.nanmax(frame.to_numpy())))
    pad = (hi - lo) * 0.08 or 0.01
    lo, hi = lo - (pad if lo < 0 else 0), hi + pad
    plot_w, plot_h = W - pad_l - pad_r, height - pad_t - pad_b
    group_w = plot_w / max(len(frame), 1)
    bar_w = group_w * 0.8 / max(frame.shape[1], 1)

    def y(v):
        return pad_t + plot_h * (1 - (v - lo) / (hi - lo))

    parts = [f'<svg viewBox="0 0 {W} {height}" class="chart" role="img" id="{chart_id}">']
    for t in ticks(lo, hi):
        parts.append(f'<line x1="{pad_l}" x2="{pad_l + plot_w}" y1="{y(t):.1f}" y2="{y(t):.1f}" class="grid"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{y(t) + 4:.1f}" class="axis" text-anchor="end">{esc(fmt(t))}</text>')
    for g, (label, row) in enumerate(frame.iterrows()):
        gx = pad_l + g * group_w + group_w * 0.1
        for k, (col, value) in enumerate(row.items()):
            if value is None or math.isnan(value):
                continue
            y0, y1 = sorted((y(0), y(value)))
            parts.append(f'<rect x="{gx + k * bar_w:.1f}" y="{y0:.1f}" width="{bar_w - 1:.1f}" height="{max(y1 - y0, 0.5):.1f}" rx="2" '
                         f'style="fill:var({colors[col]})" data-tip="{esc(label)}, {esc(col)}: {esc(fmt(value))}"/>')
        parts.append(f'<text x="{pad_l + g * group_w + group_w / 2:.1f}" y="{height - 10}" class="axis" text-anchor="middle">{esc(label)}</text>')
    parts.append(f'<line x1="{pad_l}" x2="{pad_l + plot_w}" y1="{y(0):.1f}" y2="{y(0):.1f}" class="baseline"/>')
    parts.append("</svg>")
    return "\n".join(parts)
