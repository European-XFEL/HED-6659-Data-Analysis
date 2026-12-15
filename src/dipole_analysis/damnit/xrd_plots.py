"""Plotly previews for VAREX lineouts and the fitted preshot contribution."""

from itertools import cycle

import plotly.graph_objects as go

_Q_AXIS = "Scattering vector q [Å⁻¹]"
_SHOT = "#1f77b4"
_PRESHOT = "#e67e22"


def lineout_preview(curves):
    """Compare exposures against q using one selectable quantity at a time."""
    has_fit = "scaled_preshot" in curves
    fields = (
        ("intensity", "Intensity", "Intensity [counts]"),
        ("sigma", "Sigma", "Sigma [counts]"),
        ("count", "Contributing pixels", "Contributing pixels"),
    )
    fitted_preshot = None
    if has_fit:
        fitted_preshot = f"preshot (tid={curves.attrs['preshot_train_id']})"
    fig = go.Figure()
    trace_fields = []
    preshot_colors = cycle((_PRESHOT, "#009e73", "#aa4499", "#756bb1"))
    q = curves.q.values.tolist()
    for label in curves.exposure.values.tolist():
        curve = curves.sel(exposure=label)
        is_shot = curve.kind.item() == "shot"
        color = _SHOT if is_shot else next(preshot_colors)
        for field, _, _ in fields:
            is_intensity = field == "intensity"
            is_unscaled = label == fitted_preshot and is_intensity
            fig.add_trace(
                go.Scatter(
                    x=q,
                    y=curve[field].values.tolist(),
                    mode="lines",
                    name=f"unscaled {label}" if is_unscaled else label,
                    line={
                        "color": "#777777" if is_unscaled else color,
                        "dash": "dot"
                        if is_unscaled
                        else "solid"
                        if is_shot
                        else "dash",
                    },
                    visible="legendonly" if is_unscaled else is_intensity,
                )
            )
            trace_fields.append(field)
    if has_fit:
        multiplier = curves.attrs["shock_fraction"]
        fig.add_trace(
            go.Scatter(
                x=q,
                y=curves.scaled_preshot.values.tolist(),
                mode="lines",
                name=f"{multiplier:.6f} × {fitted_preshot}",
                line={"color": _PRESHOT, "dash": "dash"},
                visible=True,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=q,
                y=curves.difference.values.tolist(),
                mode="lines",
                name="shot − scaled preshot",
                line={"color": _SHOT, "dash": "dashdot"},
                visible=True,
            )
        )
        trace_fields.extend(("intensity", "intensity"))
    default_visibility = [trace.visible for trace in fig.data]
    fig.update_layout(
        title="Azimuthal lineouts",
        xaxis_title=_Q_AXIS,
        yaxis_title=fields[0][2],
        hovermode="x unified",
        margin={"t": 105},
        updatemenus=[
            {
                "type": "dropdown",
                "active": 0,
                "x": 0,
                "xanchor": "left",
                "y": 1,
                "yanchor": "bottom",
                "buttons": [
                    {
                        "label": label,
                        "method": "update",
                        "args": [
                            {
                                "visible": (
                                    default_visibility
                                    if field == "intensity"
                                    else [kind == field for kind in trace_fields]
                                )
                            },
                            {"yaxis.title.text": title, "yaxis.autorange": True},
                        ],
                    }
                    for field, label, title in fields
                ],
            }
        ],
    )
    return fig
