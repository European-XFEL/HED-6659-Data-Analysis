"""Render the finalized shot as rich text for Metro's value display."""

from html import escape
from math import isfinite

_CAMERA_FIELDS = (
    ("sweep_ns", "Sweep", "ns"),
    ("sweep_delay_ns", "Sweep delay", "ns"),
    ("fel_ns", "FEL", "ns"),
    ("etalon_thickness_mm", "Etalon", "mm"),
    ("motor_displacement_mm", "Motor", "mm"),
    ("sensitivity_m_per_s", "Sensitivity", "m/s"),
    ("temporal_delay_ns", "Temporal delay", "ns"),
    ("zero_delay_position_mm", "Zero-delay position", "mm"),
)


def _measurements(values, fields):
    return [
        f"{label} {values[key]:.6g} {unit}"
        for key, label, unit in fields
        if values.get(key) is not None and isfinite(values[key])
    ]


def render_shot(shot, *, font_size_pt):
    timing = shot.trigger_payload
    title = f"DiPOLE shot · train {shot.trigger_id}"
    if shot.run_id is not None:
        title += f" · run {shot.run_id}"
    details = _measurements(
        timing,
        (
            ("dipole_energy_j", "Energy", "J"),
            ("dipole_delay_ns", "Delay", "ns"),
        ),
    )
    times = ", ".join(f"{time:.3f}" for time in shot.shock_times_ns)
    shock = f"Confirmed shocks {times} ns" if times else "No confirmed VISAR shock"
    font_size = max(1, int(font_size_pt))
    detail_style = f'colspan="3" style="font-size: {font_size * 0.8:g}pt"'
    parts = [
        f'<div align="left" style="font-size: {font_size}pt">',
        f"<b>{title}</b><br>",
    ]
    if timing.get("sample"):
        parts.append(f"Sample {escape(timing['sample'])}<br>")
    if details:
        parts.append(" · ".join(details) + "<br>")
    parts.extend(
        (
            f"{shock}<br>",
            '<table width="100%" cellspacing="4" cellpadding="2">',
            (
                '<tr><th align="left">Camera</th>'
                '<th align="right">Recorded ID</th>'
                '<th align="right">Offset</th></tr>'
            ),
        )
    )

    for camera, match in shot.matches.items():
        name = escape(camera.replace("VISAR_", "VISAR "))
        recorded = (
            match.recorded_id if match.recorded_id is not None else match.status.title()
        )
        offset = "—" if match.offset is None else f"{match.offset:+d}"
        parts.append(
            f'<tr><td><b>{name}</b></td><td align="right">{recorded}</td>'
            f'<td align="right">{offset}</td></tr>'
        )
        if camera in shot.frames:
            image, _, _ = shot.frames[camera].payload
            settings = _measurements(image.attrs, _CAMERA_FIELDS)
            if settings:
                # Break paired settings into short lines in narrow Metro widgets.
                lines = [
                    " · ".join(settings[i : i + 2]) for i in range(0, len(settings), 2)
                ]
                text = "<br>".join(lines)
                parts.append(f"<tr><td {detail_style}>{text}</td></tr>")
        elif match.candidate_ids:
            candidates = ", ".join(map(str, match.candidate_ids))
            parts.append(f"<tr><td {detail_style}>Candidates {candidates}</td></tr>")

    parts.append("</table></div>")
    return "".join(parts)


def render_varex(info, *, font_size_pt):
    size = max(1, int(font_size_pt))
    lines = ["<b>VAREX</b>", escape(info["status"])]
    if info.get("kind") == "preshot":
        lines[0] = "<b>VAREX preshot</b>"
    elif info["multiplier"] is not None:
        lines.append(
            f"Preshot train {info['preshot_train_id']} · Scale ×{info['multiplier']:.4f}"
        )
    else:
        lines.append("No fitted preshot")
    return f'<div align="left" style="font-size: {size}pt">{"<br>".join(lines)}</div>'


def render_preshot(timing, status, font_size_pt):
    sample = timing["sample"]
    return (
        f'<div align="left" style="font-size: {max(1, font_size_pt)}pt">'
        f"<b>Preshot · train {timing['trigger_train_id']} · run {timing['run_id']}</b><br>"
        + (f"Sample {escape(sample)}<br>" if sample else "")
        + f"{status}</div>"
    )
