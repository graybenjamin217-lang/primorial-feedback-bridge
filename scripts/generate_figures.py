"""Generate the 5-figure publication suite for Paper 3 (Version 2.0).

Outputs 300-DPI PNG and vector PDF files into ./figures/.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from primorial_feedback_bridge.feedback import X_MAX, f_odd, f_pos, omega_g_matrix
from primorial_feedback_bridge.fiber_gating import principal_bandpass_diagnostics
from primorial_feedback_bridge.fredholm import (
    fredholm_commutator_blocks,
    fredholm_defect_asymptotic,
    fredholm_iterate_diagnostics,
    iterate_fredholm_eigs,
)
from primorial_feedback_bridge.primorial import (
    build_prime_channel,
    build_principal_channel_kronecker,
)
from primorial_feedback_bridge.resolvent_counting import (
    heat_kernel_eigs,
    positive_resolvent_eigs,
    super_gaussian_lift_eigs,
    trace_norm_spectral_counter,
)
from primorial_feedback_bridge.synthesis_obstructions import (
    bch_fourth_order_approx,
    bulk_spacing_ratio,
    channel_exp_closed_form,
    symmetric_multiprime_product,
)

OUT_DIR = Path("figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "lines.linewidth": 1.6,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.bbox": "tight",
    }
)


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300)
    fig.savefig(OUT_DIR / f"{stem}.pdf")
    plt.close(fig)
    print(f"Saved {OUT_DIR / stem}.png and .pdf")


def make_figure_1() -> None:
    """Section III: Fiber bandpass dynamics & V_{chi_0} basin partition (Table 2)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3))

    x = np.linspace(-3.4, 3.4, 2400)
    for n, col in zip((1, 2, 4, 8), ("#4C72B0", "#55A868", "#C44E52", "#222222")):
        y = x.copy()
        for _ in range(n):
            y = f_odd(y)
        ax1.plot(x, y, color=col, label=rf"$f_{{\mathrm{{odd}}}}^{{\circ {n}}}(x)$")

    ax1.axvspan(0.5, X_MAX, color="#55A868", alpha=0.08, label=r"Bandpass $(1/2, x_{\max})$")
    ax1.axvspan(-X_MAX, -0.5, color="#55A868", alpha=0.08)
    for b in (-X_MAX, -0.5, 0.5, X_MAX):
        ax1.axvline(b, color="#888888", linestyle=":", linewidth=1.0)
    ax1.scatter([-1, 0, 1], [-1, 0, 1], color="#D62728", zorder=5, s=36, label=r"Fixed points $\sigma(\tilde{C}_p)$")
    ax1.set_xlim(-3.4, 3.4)
    ax1.set_ylim(-1.25, 1.25)
    ax1.set_xlabel(r"Spectral coordinate $x$")
    ax1.set_ylabel(r"Iterated map $f_{\mathrm{odd}}^{\circ n}(x)$")
    ax1.set_title(r"(a) Odd Feedback Bandpass Convergence ($x_{\max} \approx 2.8875$)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

    ks = np.arange(1, 12)
    stats_v0 = [principal_bandpass_diagnostics(int(k)) for k in ks]
    bp_pct = np.array([100.0 * s["basin_pos"] / s["active_rank"] for s in stats_v0])
    bn_pct = np.array([100.0 * s["basin_neg"] / s["active_rank"] for s in stats_v0])
    abs_pct = np.array([100.0 * s["absorbed"] / s["active_rank"] for s in stats_v0])
    ej_pct = np.array([100.0 * (s["ejected_pos"] + s["ejected_neg"]) / s["active_rank"] for s in stats_v0])

    w = 0.68
    ax2.bar(ks, bp_pct, width=w, color="#4C72B0", label=r"Basin $B(+1)$")
    ax2.bar(ks, bn_pct, width=w, bottom=bp_pct, color="#64B5CD", label=r"Basin $B(-1)$")
    ax2.bar(ks, abs_pct, width=w, bottom=bp_pct + bn_pct, color="#DD8452", label=r"Absorbed ($|\mu| < 1/2$)")
    ax2.bar(ks, ej_pct, width=w, bottom=bp_pct + bn_pct + abs_pct, color="#C44E52", label=r"Ejected ($|\mu| > x_{\max}$)")
    ax2.annotate(
        r"$\mathrm{Tr}(S_{11}|_{V_{\chi_0}}) = -165$",
        xy=(11, 53.1),
        xytext=(6.4, 86.0),
        arrowprops=dict(arrowstyle="->", color="#222222", lw=1.0),
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#888888", alpha=0.92),
    )
    ax2.set_xticks(ks)
    ax2.set_ylim(0, 105)
    ax2.set_xlabel(r"Primorial stage $k$ ($\dim V_{\chi_0} = 2^k$)")
    ax2.set_ylabel("Active Spectrum Fraction (%)")
    ax2.set_title(r"(b) Principal-Character Block $V_{\chi_0}$ Basins ($k=1\text{--}11$)")
    ax2.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, "fig1_fiber_bandpass_gating")


def make_figure_2() -> None:
    """Section IV.A: Super-Gaussian resolvent lift & infrared flatness (Thm. 4.1)."""
    tau = 0.1
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3))

    lam = np.linspace(0.0, 22.0, 1200)
    ax1.semilogy(lam, positive_resolvent_eigs(lam, tau), "#4C72B0", ls="--", label=r"Resolvent $R_\tau(\lambda)$")
    ax1.semilogy(lam, heat_kernel_eigs(lam, tau), "#DD8452", ls="-.", label=r"Heat kernel $\exp(-\tau\lambda^2)$")
    ax1.semilogy(lam, np.maximum(super_gaussian_lift_eigs(lam, tau), 1e-100), "#C44E52", label=r"Super-Gaussian $\hat{\Omega}_G(R_\tau(\lambda))$")

    lam_cross = math.sqrt((math.e - 1.0) / tau)
    ax1.axvline(lam_cross, color="#333333", ls=":", lw=1.1)
    ax1.annotate(
        rf"Crossover $|\lambda| = \sqrt{{(e-1)/\tau}} \approx {lam_cross:.2f}$",
        xy=(lam_cross, math.exp(-(math.e - 1.0))),
        xytext=(lam_cross + 1.8, 1e-12),
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0),
        fontsize=8.5,
    )
    ax1.set_xlim(0, 22)
    ax1.set_ylim(1e-60, 2.0)
    ax1.set_xlabel(r"Spectral parameter $|\lambda|$")
    ax1.set_ylabel("Spectral weight (log scale)")
    ax1.set_title(rf"(a) Ultraviolet Decay Comparison ($\tau = {tau}$)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92)

    lam_ir = np.logspace(-2.5, 0.2, 400)
    ax2.loglog(lam_ir, 1.0 - positive_resolvent_eigs(lam_ir, tau), "#4C72B0", ls="--", label=r"$1 - R_\tau(\lambda) \sim \tau\lambda^2$")
    ax2.loglog(lam_ir, 1.0 - heat_kernel_eigs(lam_ir, tau), "#DD8452", ls="-.", label=r"$1 - e^{-\tau\lambda^2} \sim \tau\lambda^2$")
    ax2.loglog(lam_ir, 1.0 - super_gaussian_lift_eigs(lam_ir, tau), "#C44E52", label=r"$1 - \hat{\Omega}_G(R_\tau(\lambda)) \sim \tau^2\lambda^4$")
    ax2.loglog(lam_ir, tau * lam_ir**2, "#888888", ls=":", lw=1.0, label=r"Reference slopes $\lambda^2, \lambda^4$")
    ax2.loglog(lam_ir, (tau**2) * (lam_ir**4), "#888888", ls=":", lw=1.0)
    ax2.set_xlabel(r"Low-energy spectral parameter $|\lambda|$")
    ax2.set_ylabel(r"Infrared deviation $1 - g(\lambda)$")
    ax2.set_title(r"(b) Fourth-Order Infrared Flatness Near $\lambda = 0$")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, "fig2_super_gaussian_lift")


def make_figure_3() -> None:
    """Section IV.B: Trace-norm spectral counting convergence (Thm. 4.2, Table 3)."""
    tau, eps0 = 0.1, 0.35
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3))

    styles = {
        2: ("#4C72B0", "o", r"$k=2$ ($N_{D_2}=8$)"),
        3: ("#55A868", "s", r"$k=3$ ($N_{D_3}=93$)"),
        4: ("#C44E52", "^", r"$k=4$ ($N_{D_4}=1100$)"),
    }
    for k, (col, mk, lbl) in styles.items():
        res = trace_norm_spectral_counter(k, tau=tau, eps0=eps0, m_max=150, n_iters=14)
        ns = np.array([row[0] for row in res["history"]])
        traces = np.array([row[1] for row in res["history"]])
        s1_errs = np.array([row[2] for row in res["history"]])
        ax1.semilogy(ns, np.maximum(s1_errs, 1e-16), color=col, marker=mk, ms=4.5, label=lbl)
        ax2.plot(ns, traces / res["exact_count"], color=col, marker=mk, ms=4.5, label=lbl)

    ax1.axhline(2.22e-16, color="#333333", ls=":", lw=1.0, label="IEEE 754 float64 floor")
    ax1.set_xlim(0.5, 14.5)
    ax1.set_ylim(5e-17, 2e3)
    ax1.set_xlabel(r"Feedback iteration $n$")
    ax1.set_ylabel(r"Trace-norm error $\|\hat{\Omega}_G^{\circ n}(R_\tau(D_k)) - \Pi_{\tau,k}\|_{\mathcal{S}_1}$")
    ax1.set_title(r"(a) Super-Exponential $\mathcal{S}_1$ Convergence ($\tau=0.1, \varepsilon_0=0.35$)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92)

    ax2.axhline(1.0, color="#333333", ls=":", lw=1.1, label="Exact normalized count = 1")
    ax2.set_xlim(0.5, 14.5)
    ax2.set_ylim(0.85, 1.35)
    ax2.set_xlabel(r"Feedback iteration $n$")
    ax2.set_ylabel(r"Normalized trace $\mathrm{Tr}(\hat{\Omega}_G^{\circ n}(R_\tau)) / N_{D_k}(\tau^{-1/2})$")
    ax2.set_title(r"(b) Exact Spectral Counting Stabilization")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, "fig3_spectral_counting")


def make_figure_4() -> None:
    """Section V: Fredholm-module compression & Schatten acceleration (Thm. 5.1)."""
    tau, eps0 = 0.1, 0.35
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))

    lam = np.logspace(0.8, 1.75, 250)
    for n, col in zip((0, 1, 2), ("#4C72B0", "#55A868", "#C44E52")):
        fn = iterate_fredholm_eigs(lam, tau=tau, n=n)
        defect = np.maximum(1.0 - fn * fn, 1e-16)
        asymp = fredholm_defect_asymptotic(lam, tau=tau, n=n)
        mask = defect > 5e-16
        ax1.loglog(lam[mask], defect[mask], color=col, label=rf"$n={n}$ exact (slope $-{2**(n+1)}$)")
        ax1.loglog(lam[mask], asymp[mask], color=col, ls="--", alpha=0.75, lw=1.2)

    ax1.set_xlabel(r"Spectral parameter $|\lambda|$")
    ax1.set_ylabel(r"Fredholm defect $1 - F_n(\lambda)^2$")
    ax1.set_title(r"(a) Doubly-Exponential Schatten Decay $2(2\tau)^{-2^n}|\lambda|^{-2^{n+1}}$")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92)

    diag = fredholm_iterate_diagnostics(k=3, tau=tau, eps0=eps0, m_max=150, n_iters=11)
    ns = np.array([row[0] for row in diag["history"]])
    op_errs = np.array([row[1] for row in diag["history"]])
    s1_errs = np.array([row[2] for row in diag["history"]])

    ax2.semilogy(ns, np.maximum(op_errs, 1e-16), "#4C72B0", marker="o", ms=4.5, label=r"$\|F_n - F_{\infty,\tau}\|_{\mathrm{op}}$")
    ax2.semilogy(ns, np.maximum(s1_errs, 1e-16), "#C44E52", marker="s", ms=4.5, label=r"$\|(I - F_n^2) - \Pi_{\mathrm{def}}\|_{\mathcal{S}_1}$")
    ax2.axhline(2.22e-16, color="#333333", ls=":", lw=1.0, label="IEEE 754 float64 floor")
    ax2.set_xlim(-0.3, 11.3)
    ax2.set_ylim(5e-17, 1e2)
    ax2.set_xlabel(r"Feedback iteration $n$")
    ax2.set_ylabel("Convergence error (log scale)")
    ax2.set_title(rf"(b) Stage $k=3$ Defect Convergence ($\mathrm{{rank}}\,\Pi_{{\mathrm{{def}}}}={diag['exact_defect_rank']}$)")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92)

    rng = np.random.default_rng(7)
    m_mat = rng.standard_normal((30, 30))
    iter_labels = ["0", "1", "2", "5", r"$\infty$"]
    ranks = [
        fredholm_commutator_blocks(k=3, r=2, m_mat=m_mat, tau=tau, eps0=eps0, m_max=80, n_iters=ni)["numerical_rank"]
        for ni in (0, 1, 2, 5, None)
    ]

    ax_in = ax2.inset_axes([0.52, 0.50, 0.44, 0.43])
    x_in = np.arange(len(iter_labels))
    bars = ax_in.bar(x_in, ranks, color="#55A868", edgecolor="#222222", lw=0.6)
    ax_in.set_xticks(x_in)
    ax_in.set_xticklabels(iter_labels)
    ax_in.set_yscale("log")
    ax_in.set_ylim(40, 12000)
    ax_in.set_title(r"$\mathrm{rank}[F_n, e_2 \otimes M]$", fontsize=8.5)
    ax_in.tick_params(labelsize=7.5)
    for bar, rk in zip(bars, ranks):
        ax_in.text(bar.get_x() + bar.get_width() / 2.0, rk * 1.15, str(rk), ha="center", va="bottom", fontsize=7)

    fig.tight_layout()
    save_fig(fig, "fig4_fredholm_compression")


def make_figure_5() -> None:
    """Section VI: BCH entry, spacing rigidity, & confining potential boundary."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))

    c2 = build_prime_channel(k=3, p=2)
    c3 = build_prime_channel(k=3, p=3)
    alphas = np.logspace(-2.2, -0.7, 18)
    residuals = np.array(
        [
            float(
                np.linalg.norm(
                    omega_g_matrix(
                        channel_exp_closed_form(c2, 0.5 * a)
                        @ channel_exp_closed_form(c3, a)
                        @ channel_exp_closed_form(c2, 0.5 * a)
                    )
                    - bch_fourth_order_approx(c2, c3, a),
                    ord=2,
                )
            )
            for a in alphas
        ]
    )
    mid = len(alphas) // 2
    ax1.loglog(alphas, residuals, "o-", color="#4C72B0", ms=4.5, label=r"Measured BCH residual ($k=3$)")
    ax1.loglog(alphas, residuals[mid] * (alphas / alphas[mid]) ** 5, "--", color="#C44E52", label=r"Reference slope $O(\alpha^5)$")
    ax1.set_xlabel(r"Coupling amplitude $\alpha$")
    ax1.set_ylabel(r"$\|\hat{\Omega}_G(e^{\alpha\tilde{C}_2/2}e^{\alpha\tilde{C}_3}e^{\alpha\tilde{C}_2/2}) - \mathrm{BCH}_4(\alpha)\|_2$")
    ax1.set_title(r"(a) Fourth-Order Symmetric BCH Commutator Entry")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    ks_r = [8, 9, 10]
    r_log_vals, r_om_vals = [], []
    for k in ks_r:
        ch_v0 = [build_principal_channel_kronecker(k, j) for j in range(k)]
        a_sym = symmetric_multiprime_product(ch_v0, alpha=0.5)
        r_log_vals.append(bulk_spacing_ratio(np.log(np.linalg.eigvalsh(a_sym))))
        r_om_vals.append(bulk_spacing_ratio(np.linalg.eigvalsh(omega_g_matrix(a_sym))))

    ax_in = ax1.inset_axes([0.48, 0.13, 0.48, 0.42])
    x_pos = np.arange(len(ks_r))
    ax_in.bar(x_pos - 0.17, r_log_vals, width=0.32, color="#4C72B0", label=r"$\log A_{\mathrm{sym}}$")
    ax_in.bar(x_pos + 0.17, r_om_vals, width=0.32, color="#DD8452", label=r"$\hat{\Omega}_G(A_{\mathrm{sym}})$")
    ax_in.axhline(0.3863, color="#555555", ls=":", lw=1.0)
    ax_in.axhline(0.5307, color="#C44E52", ls="--", lw=1.0)
    ax_in.text(2.45, 0.39, "Poisson", fontsize=6.5, ha="right", color="#555555")
    ax_in.text(2.45, 0.535, "GOE", fontsize=6.5, ha="right", color="#C44E52")
    ax_in.set_xticks(x_pos)
    ax_in.set_xticklabels([f"k={k}" for k in ks_r])
    ax_in.set_ylim(0.32, 0.58)
    ax_in.set_title(r"Bulk $\langle r \rangle$ on $V_{\chi_0}$", fontsize=8.5)
    ax_in.tick_params(labelsize=7.5)
    ax_in.legend(loc="lower left", fontsize=6.5, frameon=True)

    y_line = np.linspace(-2.1, 3.8, 1000)
    v_y = y_line * (1.0 - np.exp(-y_line))
    ax2.plot(y_line, v_y, "#222222", lw=2.0, label=r"$V(y) = y(1 - e^{-y})$")
    ax2.plot(y_line[y_line > 0], y_line[y_line > 0], "#888888", ls=":", lw=1.0, label=r"Asymptotic ramp $y$ ($y\to+\infty$)")
    for p, col in {2: "#4C72B0", 3: "#55A868", 5: "#DD8452", 7: "#C44E52"}.items():
        lp = math.log(p)
        fp = f_pos(np.exp(y_line - lp))
        ax2.plot(y_line, fp, color=col, lw=1.3, alpha=0.88, label=rf"$f_{{{p}}}(y)$ at $\ln {p} \approx {lp:.2f}$")
        ax2.fill_between(y_line, 0, fp, color=col, alpha=0.07)

    ax2.set_xlim(-2.1, 3.8)
    ax2.set_ylim(-0.1, 5.2)
    ax2.set_xlabel(r"Logarithmic dilation coordinate $y = \ln x$")
    ax2.set_ylabel(r"Potential $V(y)$ / Bump envelope $f_p(y)$")
    ax2.set_title(r"(b) Scope Boundary: Confining Potential & Prime Bumps on $\mathbb{R}$")
    ax2.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, "fig5_bch_rigidity_confining_boundary")


if __name__ == "__main__":
    make_figure_1()
    make_figure_2()
    make_figure_3()
    make_figure_4()
    make_figure_5()
