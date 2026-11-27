import numpy as np
from matplotlib.figure import Figure
from scipy.optimize import minimize


def estimate_shock_fraction(preshot, shot):
    """Fit the notebook's preshot multiplier to two 1D intensities on the same q grid."""
    preshot = np.asarray(preshot, dtype=float)
    shot = np.asarray(shot, dtype=float)
    if preshot.ndim != 1 or preshot.shape != shot.shape:
        raise ValueError("Expected two 1D lineouts of equal length")

    valid = np.isfinite(preshot) & np.isfinite(shot)
    preshot, shot = preshot[valid], shot[valid]
    if not preshot.size or preshot.max() <= 0:
        raise ValueError("No positive preshot intensity in the shared finite bins")
    weights = preshot / preshot.max()

    def objective(multiplier):
        residual = (shot - multiplier * preshot) * weights
        return np.sum(np.where(residual >= 0, 0.5, 1.0) * residual**2)

    fit = minimize(
        objective, 0.5, method="trust-constr", bounds=[(0, 1)],
        tol=1e-8, options={"maxiter": 500},
    )
    if not fit.success:
        raise ValueError(f"Shock fraction fit failed: {fit.message}")
    return float(fit.x[0])


def plot_shock_fraction(q, preshot, shot, fraction, preshot_id, shot_id):
    """Show the fitted preshot contribution and the signed residual in detector counts."""
    fitted = fraction * preshot
    fig = Figure(figsize=(9, 6), layout="constrained")
    overlay, residual = fig.subplots(2, 1, sharex=True, height_ratios=(2, 1))
    overlay.set_title(f"Shock fraction = {fraction:.4f}")
    overlay.plot(q, shot, color="tab:blue", label=f"Shot {shot_id}")
    overlay.plot(q, fitted, "--", color="tab:orange", label=f"Scaled preshot {preshot_id}")
    overlay.set_ylabel("Intensity [counts]")
    overlay.legend()

    residual.axhline(0, color="0.6", linewidth=0.8)
    residual.plot(q, shot - fitted, color="tab:blue")
    residual.set_ylabel("Shot − scaled preshot\n[counts]")
    residual.set_xlabel(r"Scattering vector $q$ [$\AA^{-1}$]")
    return fig
