"""Plotly previews for VAREX lineouts and the fitted preshot contribution."""

from itertools import cycle

import plotly.graph_objects as go
from plotly.subplots import make_subplots

_Q_AXIS = "Scattering vector q [Å⁻¹]"
_SHOT = "#1f77b4"
_PRESHOT = "#e67e22"


def lineout_preview(curves):
    """Compare every exposure on shared q axes with a separate scale per quantity."""
    fields = (
        ("intensity", "Intensity [counts]"),
        ("count", "Contributing pixels"),
        ("sigma", "Sigma [counts]"),
    )
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.5, 0.25, 0.25],
        vertical_spacing=0.05,
    )
    preshot_colors = cycle((_PRESHOT, "#009e73", "#aa4499", "#756bb1"))
    q = curves.q.values.tolist()
    for label in curves.exposure.values.tolist():
        curve = curves.sel(exposure=label)
        is_shot = curve.kind.item() == "shot"
        color = _SHOT if is_shot else next(preshot_colors)
        for row, (field, _) in enumerate(fields, start=1):
            fig.add_trace(
                go.Scatter(
                    x=q,
                    y=curve[field].values.tolist(),
                    mode="lines",
                    name=label,
                    line={"color": color, "dash": "solid" if is_shot else "dash"},
                    legendgroup=label,
                    showlegend=row == 1,
                ),
                row=row,
                col=1,
            )
    for row, (_, title) in enumerate(fields, start=1):
        fig.update_yaxes(title_text=title, row=row, col=1)
    fig.update_xaxes(title_text=_Q_AXIS, row=3, col=1)
    fig.update_layout(title="Azimuthal lineouts", hovermode="x unified")
    return fig


def shock_fraction_preview(fit):
    """Compare the shot with its scaled preshot, with the raw preshot selectable."""
    shot = f"shot (tid={fit.attrs['shot_train_id']})"
    preshot = f"preshot (tid={fit.attrs['preshot_train_id']})"
    multiplier = fit.shock_fraction.item()
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[2, 1],
        vertical_spacing=0.06,
    )
    q = fit.q.values.tolist()
    for field, name, color, dash, row in (
        ("shot", shot, _SHOT, "solid", 1),
        ("preshot", f"unscaled {preshot}", "#777777", "dot", 1),
        ("scaled_preshot", f"{multiplier:.6f} × {preshot}", _PRESHOT, "dash", 1),
        ("difference", "shot − scaled preshot", _SHOT, "solid", 2),
    ):
        fig.add_trace(
            go.Scatter(
                x=q,
                y=fit[field].values.tolist(),
                mode="lines",
                name=name,
                visible="legendonly" if field == "preshot" else True,
                line={"color": color, "dash": dash},
            ),
            row=row,
            col=1,
        )
    fig.update_yaxes(title_text="Intensity [counts]", row=1, col=1)
    fig.update_yaxes(
        title_text="Difference [counts]",
        zeroline=True,
        zerolinecolor="#888888",
        row=2,
        col=1,
    )
    fig.update_xaxes(title_text=_Q_AXIS, row=2, col=1)
    fig.update_layout(
        title=f"Shock fraction = {multiplier:.4f}",
        hovermode="x unified",
    )
    return fig
