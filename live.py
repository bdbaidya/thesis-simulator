import dash
from dash import dcc, html
from dash.dependencies import Input, Output, State
import plotly.graph_objects as go
import numpy as np
from scipy.stats import norm

# ─────────────────────────────────────────────────────────────────────────────
# APP INIT
# ─────────────────────────────────────────────────────────────────────────────
FA = "https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css"
GF = ("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&"
      "family=JetBrains+Mono:wght@400;600&display=swap")
app = dash.Dash(__name__, external_stylesheets=[FA, GF])
app.title = "PPO-rp Microgrid Agent · Live Simulation"

# Inject responsive CSS via index_string
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
            html, body {
                height: 100%;
                overflow: hidden;
            }
            #root, #_dash-app-content {
                height: 100%;
            }
            /* KPI row */
            .kpi-row {
                display: flex;
                gap: 10px;
                flex-wrap: nowrap;
            }
            .kpi-row > * {
                flex: 1 1 0;
                min-width: 0;
            }
            /* 3-column grid */
            .main-grid {
                display: flex;
                gap: 14px;
                flex: 1;
                min-height: 0;
            }
            .main-grid > * {
                flex: 1 1 0;
                min-width: 0;
                display: flex;
                flex-direction: column;
                gap: 10px;
            }
            /* Cards stretch to fill column */
            .col-card {
                flex: 1 1 0;
                min-height: 0;
                overflow: hidden;
                display: flex;
                flex-direction: column;
            }
            /* Graphs fill card */
            .col-card .js-plotly-plot,
            .col-card .plotly-graph-div {
                flex: 1 1 0 !important;
                min-height: 0 !important;
            }
            /* Math block compact */
            .math-block {
                flex-shrink: 0;
            }
            /* Responsive: stack on narrow screens */
            @media (max-width: 1100px) {
                html, body { overflow: auto; }
                .kpi-row { flex-wrap: wrap; }
                .main-grid { flex-direction: column; }
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
'''

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
P_MAX          = 2.5
BATTERY_CAP    = 5.0
DT             = 0.25
PENALTY_LAMBDA = 100.0
PPO_EPSILON    = 0.2

# ── Colour palette (light/white theme) ───────────────────────────────────────
C_BG       = "#F7F8FA"
C_WHITE    = "#FFFFFF"
C_BORDER   = "#E2E8F0"
C_TEXT     = "#1E293B"
C_MUTED    = "#64748B"
C_LIGHT    = "#F1F5F9"

C_BLUE     = "#2563EB"
C_SKY      = "#0EA5E9"
C_GREEN    = "#10B981"
C_AMBER    = "#F59E0B"
C_RED      = "#EF4444"
C_PURPLE   = "#8B5CF6"
C_ORANGE   = "#F97316"
C_INDIGO   = "#6366F1"

# ── Shared plot style ─────────────────────────────────────────────────────────
FONT_MONO = "JetBrains Mono, monospace"
FONT_SANS = "Inter, sans-serif"

PLOT_BASE = dict(
    plot_bgcolor  = C_WHITE,
    paper_bgcolor = "rgba(0,0,0,0)",
    font          = dict(family=FONT_SANS, color=C_TEXT, size=10),
    autosize      = True,
)
AXIS_STYLE = dict(
    showgrid      = True,
    gridcolor     = "#F1F5F9",
    gridwidth     = 1,
    zeroline      = True,
    zerolinecolor = "#CBD5E1",
    zerolinewidth = 1,
    linecolor     = C_BORDER,
    linewidth     = 1,
    showline      = True,
    tickfont      = dict(family=FONT_MONO, size=9, color=C_MUTED),
    title_font    = dict(family=FONT_SANS, size=10, color=C_TEXT),
)


# ─────────────────────────────────────────────────────────────────────────────
# MOCK ACTOR (Upgraded with Economic Intelligence)
# ─────────────────────────────────────────────────────────────────────────────
def mock_actor_network(soc, p_pv, p_uac, omega_draw, omega_feed):
    # 1. Base Physical Balancing (Try to balance household load first)
    net_load = p_uac - p_pv
    ideal_mu = -net_load / P_MAX

    # 2. Economic Arbitrage (The "Learned" RL Policy)

    # A. "Buy Low": If grid draw price is very cheap (<= $0.12), charge from the grid!
    if omega_draw <= 0.12:
        ideal_mu += 0.8  # Strong incentive to charge

    # B. "Avoid High Costs": If grid draw is expensive (>= $0.30), discharge aggressively
    elif omega_draw >= 0.30:
        ideal_mu -= 0.5  # Strong incentive to discharge

    # C. "Sell High": If grid feed-in tariff is lucrative (>= $0.14), discharge to sell!
    if omega_feed >= 0.14:
        ideal_mu -= 0.7  # Strong incentive to export to grid

    # 3. PPO-rp Safety Boundaries (Protect the battery from constraints)
    if soc > 0.85 and ideal_mu > 0:
        ideal_mu *= 0.05  # Override: Stop charging if battery is nearly full
    if soc < 0.15 and ideal_mu < 0:
        ideal_mu *= 0.05  # Override: Stop discharging if battery is nearly empty

    # 4. Final Output Formatting
    mu = float(np.clip(ideal_mu, -1.0, 1.0))
    sigma = float(np.clip(0.02 + 0.15 * (0.5 - abs(soc - 0.5)) * 2, 0.02, 0.40))

    return mu, sigma


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE BUILDERS  (all use autosize=True, no hard-coded height)
# ─────────────────────────────────────────────────────────────────────────────

def build_nn_figure(mu, sigma):
    fig = go.Figure()
    x_in, x_h1, x_h2, x_out = 0.0, 1.0, 2.0, 3.0
    y_in  = [5, 4, 3, 2, 1]   # 5 inputs matching state s_t
    y_h1  = [4.5, 3.0, 1.5, 0.0]
    y_h2  = [4.0, 2.5, 1.0]
    y_out = [3.25, 1.75]
    layers = [(x_in, y_in), (x_h1, y_h1), (x_h2, y_h2), (x_out, y_out)]

    for (xa, ya), (xb, yb) in zip(layers[:-1], layers[1:]):
        for a in ya:
            for b in yb:
                fig.add_trace(go.Scatter(
                    x=[xa, xb], y=[a, b], mode="lines",
                    line=dict(color="rgba(37,99,235,0.10)", width=0.9),
                    hoverinfo="none", showlegend=False))

    node_colors = [C_BLUE, "#94A3B8", "#94A3B8", C_PURPLE]
    node_sizes  = [11, 13, 13, 17]
    node_labels = [["SoC","PV","UAC","Ω_D","Ω_F"], None, None, ["μ","σ"]]

    for (x_pos, y_pos), col, sz, lbl in zip(layers, node_colors, node_sizes, node_labels):
        txt = lbl if lbl else [""]*len(y_pos)
        tp  = ("middle left"  if x_pos == x_in  else
               "middle right" if x_pos == x_out else "top center")
        fig.add_trace(go.Scatter(
            x=[x_pos]*len(y_pos), y=y_pos, mode="markers+text",
            marker=dict(size=sz, color=col,
                        line=dict(color="white", width=1.5),
                        opacity=0.95),
            text=txt, textposition=tp,
            textfont=dict(size=8, color=C_MUTED),
            hoverinfo="none", showlegend=False))

    for txt, yy in zip([f"μ = {mu:+.3f}", f"σ = {sigma:.3f}"], y_out):
        fig.add_annotation(x=3.18, y=yy, text=f"<b>{txt}</b>",
                           showarrow=False, xanchor="left",
                           font=dict(size=11, color=C_PURPLE, family=FONT_MONO))

    fig.update_layout(**PLOT_BASE,
        margin=dict(l=10, r=70, t=10, b=10),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False,
                   range=[-0.3, 4.3], showline=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False,
                   range=[-0.5, 5.7], showline=False),
    )
    return fig


def build_policy_figure(mu, sigma, sampled_a):
    x    = np.linspace(-1.5, 1.5, 600)
    y    = norm.pdf(x, mu, sigma)
    y_s  = norm.pdf(sampled_a, mu, sigma)
    peak = norm.pdf(mu, mu, sigma)

    # Guard: if sigma is tiny the mask may select <2 points, making the
    # filled polygon degenerate and triggering a Plotly warning.
    mask = (x >= mu - sigma) & (x <= mu + sigma)
    if mask.sum() >= 2:
        x_shade = np.concatenate([x[mask], x[mask][::-1]])
        y_shade = np.concatenate([y[mask], np.zeros(mask.sum())])
    else:
        x_shade = np.array([mu - sigma, mu, mu + sigma, mu + sigma, mu, mu - sigma])
        y_shade = np.array([0, peak * 0.5, 0, 0, 0, 0])

    # Clamp y-axis: show at most 1.15× the peak density so the sampled
    # action marker stays visible even when sigma is very small.
    y_max = min(peak * 1.15, peak + 2.0)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=x_shade, y=y_shade, fill="toself",
        fillcolor="rgba(37,99,235,0.07)",
        line=dict(width=0), hoverinfo="none", showlegend=False))

    fig.add_trace(go.Scatter(
        x=x, y=y, mode="lines",
        line=dict(color=C_BLUE, width=2.5),
        name="π(a|s)", showlegend=True,
        hovertemplate="a=%{x:.3f}<br>p=%{y:.3f}<extra></extra>"))

    fig.add_shape(type="line", x0=mu, x1=mu, y0=0, y1=peak,
                  line=dict(color=C_BLUE, width=1.5, dash="dot"))
    fig.add_annotation(x=mu, y=peak, text="μ", showarrow=False,
                       font=dict(size=10, color=C_BLUE), yshift=10)

    fig.add_trace(go.Scatter(
        x=[sampled_a], y=[y_s], mode="markers",
        marker=dict(size=12, color=C_RED, symbol="diamond",
                    line=dict(color="white", width=2)),
        name=f"aₜ = {sampled_a:+.3f}", showlegend=True,
        hovertemplate=f"Sampled: {sampled_a:+.3f}<extra></extra>"))

    fig.add_vline(x=0, line=dict(color=C_BORDER, width=1, dash="dot"))

    fig.update_layout(**PLOT_BASE,
        margin=dict(l=50, r=20, t=18, b=44),
        xaxis=dict(**AXIS_STYLE, title="Action  aₜ",
                   range=[-1.6, 1.6], dtick=0.5,
                   tickvals=[-1.0, -0.5, 0.0, 0.5, 1.0]),
        yaxis=dict(**AXIS_STYLE, title="Density", range=[0, y_max]),
        legend=dict(x=0.02, y=0.98, font=dict(size=9, family=FONT_SANS),
                    bgcolor="rgba(255,255,255,0.8)",
                    bordercolor=C_BORDER, borderwidth=1),
        showlegend=True,
    )
    return fig


def build_power_bar(p_pv, p_uac, p_ess, p_g):
    # Sign convention: generation = positive, consumption/draw = negative.
    # P_ESS > 0 → charging (consuming grid power); < 0 → discharging (supplying).
    # P_GCP > 0 → net grid draw; < 0 → net grid feed (export).
    labels = ["☀ PV Gen", "🏠 UAC Load", "🔋 ESS", "⚡ GCP Net"]
    values = [p_pv, -p_uac, -p_ess, -p_g]   # flip so generation is +, consumption is –
    colors = [
        C_AMBER,                              # PV always positive/amber
        C_ORANGE,                             # load always negative/orange
        C_PURPLE if p_ess >= 0 else C_SKY,   # charging=purple, discharging=sky
        C_GREEN  if p_g  <= 0 else C_RED,    # export=green (good), import=red (cost)
    ]
    border = ["rgba(0,0,0,0.08)"] * 4

    fig = go.Figure(go.Bar(
        x=labels, y=values,
        marker=dict(color=colors, line=dict(color=border, width=1)),
        text=[f"{v:+.2f} kW" for v in values],
        textposition="outside",
        textfont=dict(size=10, family=FONT_MONO, color=C_TEXT),
        width=0.5,
    ))
    fig.add_hline(y=0, line=dict(color=C_MUTED, width=1))
    fig.update_layout(**PLOT_BASE,
        margin=dict(l=50, r=20, t=20, b=36),
        xaxis=dict(color=C_MUTED, showgrid=False, linecolor=C_BORDER,
                   linewidth=1, showline=True,
                   tickfont=dict(family=FONT_MONO, size=9, color=C_MUTED)),
        yaxis=dict(**AXIS_STYLE, title="Power (kW)  [+ = gen / export]"),
        bargap=0.35,
    )
    return fig


def build_reward_gauge(total_reward, r_eco, penalty):
    col = (C_GREEN if total_reward > 0
           else C_AMBER if total_reward > -0.5
           else C_RED)
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=total_reward,
        delta={"reference": 0, "valueformat": ".3f",
               "increasing": {"color": C_GREEN},
               "decreasing": {"color": C_RED}},
        number={"valueformat": ".3f",
                "font": {"size": 22, "family": FONT_MONO, "color": C_TEXT}},
        title={"text": f"r_eco = {r_eco:+.3f}   |   penalty = {penalty:.3f}",
               "font": {"size": 10, "color": C_MUTED, "family": FONT_SANS}},
        gauge={
            "axis": {"range": [-2.5, 0.6], "nticks": 8,
                     "tickfont": {"size": 8, "family": FONT_MONO},
                     "tickcolor": C_MUTED},
            "bar":  {"color": col, "thickness": 0.22},
            "bgcolor": C_LIGHT,
            "borderwidth": 0,
            "steps": [
                {"range": [-2.5, -0.5], "color": "#FEE2E2"},
                {"range": [-0.5,  0.0], "color": "#FEF3C7"},
                {"range": [ 0.0,  0.6], "color": "#D1FAE5"},
            ],
            "threshold": {"line": {"color": C_TEXT, "width": 2},
                          "thickness": 0.8, "value": 0},
        }
    ))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=FONT_SANS, color=C_TEXT),
                      margin=dict(l=20, r=20, t=30, b=10),
                      autosize=True)
    return fig


def build_gradient_ascent(advantage):
    """
    Landscape-style objective surface J(θ) plot.

    Shows a smooth reward landscape with a local minimum, rising slope,
    global maximum, and descending tail — mirroring the classic gradient
    ascent diagram.  The current policy position is derived from the
    advantage so the agent dot moves live with each simulation step.
    Gradient ascent arrows step up from the current position toward the peak.
    """
    A   = advantage
    eps = PPO_EPSILON

    # ── θ axis: policy parameter space (normalised 0→1) ─────────────────────
    theta = np.linspace(0.0, 1.0, 600)

    # ── Objective landscape: local valley → global peak → descent ───────────
    # Composed of a mix of Gaussians to mimic the reference image shape.
    peak_mu    = 0.62
    peak_sigma = 0.13
    valley_mu  = 0.38
    valley_amp = 0.18

    J = (
          norm.pdf(theta, peak_mu, peak_sigma) * peak_sigma * np.sqrt(2 * np.pi)
        - valley_amp * norm.pdf(theta, valley_mu, 0.09) * 0.09 * np.sqrt(2 * np.pi)
        + 0.10 * theta
    )
    # Normalise to [0, 1]
    J = (J - J.min()) / (J.max() - J.min())

    # ── Current policy position driven by advantage ──────────────────────────
    # Map advantage (roughly −2..+1) → position on the left slope (0.20..0.56).
    # Hard-clamp to 0.56 so agent stays strictly left of the peak and arrows
    # always point uphill regardless of advantage magnitude.
    agent_theta = float(np.clip(0.30 + 0.35 * (A + 1.5) / 2.5, 0.20, 0.56))
    agent_J     = float(np.interp(agent_theta, theta, J))

    # ── Gradient ascent arrow waypoints (4 steps up the slope) ──────────────
    # Target just before the peak; enforce step_size > 0 so arrows never
    # go backwards even when agent is already close to the peak.
    target_theta = min(peak_mu - 0.03, 0.97)
    n_steps      = 4
    step_size    = max((target_theta - agent_theta) / n_steps, 0.01)
    arrow_thetas = [agent_theta + i * step_size for i in range(1, n_steps + 1)]
    arrow_Js     = [float(np.interp(t, theta, J)) for t in arrow_thetas]

    # ── Gradient tangent line (dashed, at the agent position) ───────────────
    # Use a symmetric finite difference clamped to valid theta range so that
    # np.interp never extrapolates (which would clamp and give false zero slope
    # when agent_theta is near the left boundary).
    dh    = 0.01
    t_lo  = max(agent_theta - dh, theta[0])
    t_hi  = min(agent_theta + dh, theta[-1])
    grad_slope = float(np.interp(t_hi, theta, J) - np.interp(t_lo, theta, J)) / (t_hi - t_lo)
    tang_dx = 0.16
    tang_x  = [agent_theta - tang_dx * 0.5, agent_theta + tang_dx]
    tang_y  = [agent_J - grad_slope * tang_dx * 0.5,
               agent_J + grad_slope * tang_dx]

    # ── Global maximum position ───────────────────────────────────────────────
    peak_idx   = int(np.argmax(J))
    peak_theta = float(theta[peak_idx])
    peak_J     = float(J[peak_idx])

    fig = go.Figure()

    # ── Area fill under the curve ─────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=np.concatenate([theta, theta[::-1]]),
        y=np.concatenate([J, np.zeros_like(J)]),
        fill="toself",
        fillcolor="rgba(14,165,233,0.07)",
        line=dict(width=0),
        hoverinfo="none", showlegend=False))

    # ── Objective landscape curve ─────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=theta, y=J, mode="lines",
        line=dict(color=C_SKY, width=2.8),
        name="J(θ)  objective surface",
        hovertemplate="θ=%{x:.3f}<br>J=%{y:.3f}<extra></extra>"))

    # ── Gradient tangent (dashed amber) ──────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=tang_x, y=tang_y, mode="lines",
        line=dict(color=C_AMBER, width=1.6, dash="dash"),
        name="∇J(θ)  gradient",
        hoverinfo="none"))

    # ── Gradient ascent arrows (green) ───────────────────────────────────────
    prev_t, prev_j = agent_theta, agent_J
    for i, (at, aj) in enumerate(zip(arrow_thetas, arrow_Js)):
        fig.add_annotation(
            x=at,  y=aj,
            ax=prev_t, ay=prev_j,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True,
            arrowhead=2, arrowsize=1.4, arrowwidth=2.2,
            arrowcolor=C_GREEN)
        prev_t, prev_j = at, aj

    # ── "Gradient ascent" label near the arrows ───────────────────────────────
    mid_t = agent_theta + step_size * 2.0
    mid_j = float(np.interp(mid_t, theta, J))
    fig.add_annotation(
        x=mid_t, y=mid_j,
        text="<b>Gradient ascent</b>",
        showarrow=False,
        font=dict(size=9, color=C_GREEN, family=FONT_SANS),
        xanchor="left", yanchor="bottom",
        xshift=8, yshift=6)

    # ── Global maximum marker ─────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=[peak_theta], y=[peak_J], mode="markers",
        marker=dict(size=13, color=C_RED, symbol="star",
                    line=dict(color="white", width=1.8)),
        name="Global maximum",
        hovertemplate=f"θ={peak_theta:.3f}<br>J={peak_J:.3f}<extra></extra>"))
    fig.add_annotation(
        x=peak_theta, y=peak_J,
        text="<b>Global maximum</b>",
        showarrow=False,
        font=dict(size=9, color=C_RED, family=FONT_SANS),
        xanchor="center", yanchor="bottom", yshift=12)

    # ── Current policy (agent) dot ────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=[agent_theta], y=[agent_J], mode="markers",
        marker=dict(size=14, color=C_INDIGO, symbol="circle",
                    line=dict(color="white", width=2.5)),
        name=f"Policy θ  (Aₜ={A:+.3f})",
        hovertemplate=f"θ={agent_theta:.3f}<br>J={agent_J:.3f}<extra></extra>"))
    fig.add_annotation(
        x=agent_theta, y=agent_J,
        text=f"<b>θ  (Aₜ={A:+.3f})</b>",
        showarrow=False,
        font=dict(size=9, color=C_INDIGO, family=FONT_MONO),
        xanchor="right", yanchor="top",
        xshift=-10, yshift=-6)

    # ── Clip region band (PPO constraint shown as shaded column) ─────────────
    fig.add_shape(type="rect",
        x0=max(agent_theta - eps * 0.5, 0.0),
        x1=min(agent_theta + eps * 0.5, 1.0),
        y0=0, y1=1.05,
        fillcolor="rgba(37,99,235,0.07)",
        line=dict(color=C_BLUE, width=0.8, dash="dot"),
        layer="below")
    fig.add_annotation(
        x=agent_theta, y=1.04,
        text=f"<b>ε-clip = ±{eps}</b>",
        showarrow=False,
        font=dict(size=8, color=C_BLUE, family=FONT_SANS),
        yanchor="top")

    # ── Advantage badge (top-left) ────────────────────────────────────────────
    adv_col = C_GREEN if A >= 0 else C_RED
    fig.add_annotation(
        x=0.01, y=1.04,
        text=f"<b>Aₜ = {A:+.4f}</b>",
        showarrow=False, xanchor="left", yanchor="top",
        font=dict(size=10, color=adv_col, family=FONT_MONO))

    fig.update_layout(**PLOT_BASE,
        margin=dict(l=58, r=20, t=28, b=48),
        xaxis=dict(**AXIS_STYLE,
                   title="Policy parameter space  θ",
                   range=[-0.02, 1.02],
                   tickvals=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                   tickformat=".1f"),
        yaxis=dict(**AXIS_STYLE,
                   title="Objective  J(θ)",
                   range=[-0.04, 1.12],
                   tickvals=[0.0, 0.25, 0.50, 0.75, 1.0],
                   tickformat=".2f"),
        legend=dict(x=0.01, y=0.01,
                    yanchor="bottom",
                    font=dict(size=9, family=FONT_SANS),
                    bgcolor="rgba(255,255,255,0.85)",
                    bordercolor=C_BORDER, borderwidth=1),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# UI HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def card(children, extra_style=None):
    base = {
        "backgroundColor": C_WHITE,
        "border": f"1px solid {C_BORDER}",
        "borderRadius": "10px",
        "padding": "12px 14px",
        "boxShadow": "0 1px 3px rgba(0,0,0,0.06), 0 1px 2px rgba(0,0,0,0.04)",
        "display": "flex",
        "flexDirection": "column",
        "minHeight": "0",
        "overflow": "hidden",
    }
    if extra_style:
        base.update(extra_style)
    return html.Div(className="col-card", style=base, children=children)


def card_title(step_num, title, color=C_BLUE):
    return html.Div(style={
        "display": "flex", "alignItems": "center", "gap": "8px",
        "marginBottom": "8px", "paddingBottom": "8px",
        "borderBottom": f"1px solid {C_BORDER}",
        "flexShrink": "0",
    }, children=[
        html.Div(str(step_num), style={
            "backgroundColor": color, "color": "white",
            "borderRadius": "6px", "width": "20px", "height": "20px",
            "display": "flex", "alignItems": "center", "justifyContent": "center",
            "fontSize": "10px", "fontWeight": "700", "flexShrink": "0",
            "fontFamily": FONT_MONO,
        }),
        html.Div(title, style={
            "fontSize": "12px", "fontWeight": "600", "color": C_TEXT,
            "fontFamily": FONT_SANS,
        }),
    ])


def kpi_card(icon_cls, label, kpi_id, accent, slider=None, is_action=False):
    bg     = accent if is_action else C_WHITE
    txt_c  = "white" if is_action else C_TEXT
    muted  = "rgba(255,255,255,0.75)" if is_action else C_MUTED
    icon_c = "rgba(255,255,255,0.9)"  if is_action else accent
    icon_bg= "rgba(255,255,255,0.18)" if is_action else f"color-mix(in srgb, {accent} 12%, white)"

    children = [
        html.Div(style={"display": "flex", "alignItems": "center", "gap": "8px"}, children=[
            html.Div(html.I(className=icon_cls), style={
                "fontSize": "16px", "color": icon_c,
                "backgroundColor": icon_bg,
                "padding": "8px", "borderRadius": "8px", "flexShrink": "0",
            }),
            html.Div([
                html.Div(label, style={
                    "fontSize": "9px", "color": muted, "fontWeight": "600",
                    "textTransform": "uppercase", "letterSpacing": "0.07em",
                    "fontFamily": FONT_SANS,
                }),
                html.Div(id=kpi_id, style={
                    "fontSize": "15px", "fontWeight": "700", "color": txt_c,
                    "fontFamily": FONT_MONO, "lineHeight": "1.3",
                }),
            ]),
        ]),
    ]
    if slider is not None:
        children.append(html.Div(slider, style={
            "marginTop": "6px", "paddingTop": "5px",
            "borderTop": "1px solid rgba(0,0,0,0.06)",
        }))

    border = "none" if is_action else f"1px solid {C_BORDER}"
    return html.Div(style={
        "flex": "1 1 0",
        "minWidth": "0",
        "backgroundColor": bg,
        "border": border,
        "borderRadius": "10px", "padding": "10px",
        "boxShadow": "0 1px 3px rgba(0,0,0,0.07)",
        "display": "flex", "flexDirection": "column", "justifyContent": "space-between",
    }, children=children)


def math_block(latex_lines, bg=C_LIGHT):
    content = "\n\n".join(latex_lines)
    return html.Div(
        className="math-block",
        children=dcc.Markdown(content, mathjax=True,
                     style={"fontSize": "11px", "lineHeight": "1.7",
                            "color": C_TEXT, "margin": "0"}),
        style={"backgroundColor": bg, "borderRadius": "8px",
               "padding": "10px 12px", "border": f"1px solid {C_BORDER}",
               "flexShrink": "0"})


def badge(text, color, bg):
    return html.Div(text, style={
        "display": "inline-block",
        "padding": "5px 10px",
        "borderRadius": "6px",
        "fontSize": "11px",
        "fontWeight": "700",
        "color": color,
        "backgroundColor": bg,
        "border": f"1px solid {color}",
        "fontFamily": FONT_SANS,
        "letterSpacing": "0.04em",
        "textAlign": "center",
        "width": "100%",
        "flexShrink": "0",
    })


# ─────────────────────────────────────────────────────────────────────────────
# LAYOUT  — full-viewport, no scroll on wide screens
# ─────────────────────────────────────────────────────────────────────────────
app.layout = html.Div(style={
    "fontFamily": FONT_SANS,
    "backgroundColor": C_BG,
    "height": "100vh",
    "display": "flex",
    "flexDirection": "column",
    "padding": "12px 16px",
    "boxSizing": "border-box",
    "overflow": "hidden",
}, children=[

    dcc.Interval(id="loop", interval=1500, n_intervals=0, disabled=False),

    # ── HEADER ────────────────────────────────────────────────────────────────
    html.Div(style={
        "display": "flex", "justifyContent": "space-between", "alignItems": "center",
        "marginBottom": "10px", "paddingBottom": "10px",
        "borderBottom": f"1px solid {C_BORDER}",
        "flexShrink": "0",
    }, children=[
        html.Div(style={"display": "flex", "alignItems": "center", "gap": "10px"}, children=[
            html.Div(style={
                "width": "32px", "height": "32px", "borderRadius": "8px",
                "backgroundColor": C_BLUE, "display": "flex",
                "alignItems": "center", "justifyContent": "center",
                "flexShrink": "0",
            }, children=html.I(className="fas fa-brain",
                               style={"color": "white", "fontSize": "14px"})),
            html.Div([
                html.Div("PPO-rp Microgrid Agent", style={
                    "fontSize": "17px", "fontWeight": "700", "color": C_TEXT,
                    "letterSpacing": "-0.02em", "fontFamily": FONT_SANS,
                }),
                html.Div("Proximal Policy Optimisation · Energy Management Simulation",
                         style={"fontSize": "10px", "color": C_MUTED,
                                "fontFamily": FONT_MONO, "marginTop": "1px"}),
            ]),
        ]),
        html.Div(style={"display": "flex", "alignItems": "center", "gap": "10px"}, children=[
            html.Div(id="step-badge", style={
                "fontSize": "10px", "color": C_MUTED, "fontFamily": FONT_MONO,
                "backgroundColor": C_LIGHT, "border": f"1px solid {C_BORDER}",
                "borderRadius": "6px", "padding": "5px 10px",
            }),
            html.Button("⏸  Pause", id="play-pause-btn", n_clicks=0, style={
                "backgroundColor": C_RED, "color": "white", "border": "none",
                "padding": "7px 16px", "borderRadius": "7px", "cursor": "pointer",
                "fontWeight": "600", "fontSize": "11px",
                "fontFamily": FONT_SANS, "letterSpacing": "0.03em",
            }),
        ]),
    ]),

    # ── KPI ROW ───────────────────────────────────────────────────────────────
    html.Div(className="kpi-row", style={"marginBottom": "10px", "flexShrink": "0"}, children=[
        kpi_card("fas fa-battery-three-quarters", "Battery SoC",    "kpi-soc",    C_GREEN,
                 dcc.Slider(id="soc", min=0.0, max=1.0, step=0.01, value=0.5,
                            marks=None, updatemode="drag",
                            tooltip={"always_visible": False})),
        kpi_card("fas fa-solar-panel",            "PV Generation",  "kpi-pv",     C_AMBER,
                 dcc.Slider(id="p_pv", min=0.0, max=5.0, step=0.1, value=3.0,
                            marks=None, updatemode="drag",
                            tooltip={"always_visible": False})),
        kpi_card("fas fa-house",                  "Household Load", "kpi-uac",    C_ORANGE,
                 dcc.Slider(id="p_uac", min=0.0, max=5.0, step=0.1, value=1.0,
                            marks=None, updatemode="drag",
                            tooltip={"always_visible": False})),
        kpi_card("fas fa-bolt",                   "Draw Price",     "kpi-draw",   C_RED,
                 dcc.Slider(id="omega_draw", min=0.05, max=0.50, step=0.01, value=0.20,
                            marks=None, updatemode="drag",
                            tooltip={"always_visible": False})),
        kpi_card("fas fa-hand-holding-dollar",    "Feed Price",     "kpi-feed",   C_SKY,
                 dcc.Slider(id="omega_feed", min=0.01, max=0.20, step=0.01, value=0.08,
                            marks=None, updatemode="drag",
                            tooltip={"always_visible": False})),
        kpi_card("fas fa-microchip", "AI Action  (P_ESS)", "kpi-action", C_PURPLE, is_action=True),
    ]),

    # ── MAIN 3-COLUMN GRID  (flex: 1 → eats all remaining height) ────────────
    html.Div(className="main-grid", style={"flex": "1", "minHeight": "0"}, children=[

        # ── COLUMN 1 : Actor → Policy ────────────────────────────────────────
        html.Div(style={"flex": "1", "display": "flex", "flexDirection": "column",
                        "gap": "10px", "minHeight": "0"}, children=[

            card([
                card_title(1, "Actor Neural Network", C_BLUE),
                dcc.Graph(id="nn-graph", config={"displayModeBar": False},
                          style={"flex": "1", "minHeight": "0"},
                          responsive=True),
            ]),

            card([
                card_title(2, "Gaussian Policy  π_θ(a|s)", C_PURPLE),
                math_block([
                    r"$\pi_\theta(a_t|s_t) = \mathcal{N}(\mu_t,\;\sigma_t^2)$",
                    r"$\mathcal{N}(a|\mu,\sigma^2)=\dfrac{1}{\sigma\sqrt{2\pi}}"
                    r"\exp\!\left(-\dfrac{(a-\mu)^2}{2\sigma^2}\right)$",
                    r"$a_t \sim \pi_\theta \quad a_t \in [-1,\;1]$",
                ]),
                html.Div(style={"height": "6px", "flexShrink": "0"}),
                dcc.Graph(id="policy-graph", config={"displayModeBar": False},
                          style={"flex": "1", "minHeight": "0"},
                          responsive=True),
            ]),
        ]),

        # ── COLUMN 2 : Physics → Reward ──────────────────────────────────────
        html.Div(style={"flex": "1", "display": "flex", "flexDirection": "column",
                        "gap": "10px", "minHeight": "0"}, children=[

            card([
                card_title(3, "GCP Power Balance", C_AMBER),
                math_block([
                    r"$P_{GCP,t} = P_{UAC,t} - P_{PV,t} + P_{ESS,t}$",
                    r"$P_{ESS} = a_t \cdot P_{MAX},\quad a_t > 0 \Rightarrow \text{charge}$",
                ]),
                html.Div(style={"height": "6px", "flexShrink": "0"}),
                dcc.Graph(id="power-bar", config={"displayModeBar": False},
                          style={"flex": "1", "minHeight": "0"},
                          responsive=True),
            ]),

            card([
                card_title(4, "Step Reward  (PPO-rp)", C_GREEN),
                math_block([
                    r"$r_{eco} = \Omega_F P_{G,F} - \Omega_D P_{G,D}$",
                    r"$\Psi_t = \max(0,\;0.1-SoC)+\max(0,\;SoC-0.9)$",
                    r"$r_t = r_{eco} - \lambda\,\Psi_t \qquad \lambda=" + f"{int(PENALTY_LAMBDA)}" + r"$",
                ]),
                html.Div(style={"height": "6px", "flexShrink": "0"}),
                dcc.Graph(id="reward-gauge", config={"displayModeBar": False},
                          style={"flex": "1", "minHeight": "0"},
                          responsive=True),
                html.Div(id="reward-badge-div", style={"marginTop": "6px", "flexShrink": "0"}),
            ]),
        ]),

        # ── COLUMN 3 : MDP Formulation → PPO Objective ───────────────────────
        html.Div(style={"flex": "1", "display": "flex", "flexDirection": "column",
                        "gap": "10px", "minHeight": "0"}, children=[

            card([
                card_title(5, "MDP State Space", C_INDIGO),
                math_block([
                    r"$s_t = \bigl[SoC_t,\;P_{PV,t},\;P_{UAC,t},\;\Omega_D,\;\Omega_F\bigr]$",
                    r"$a_t \in [-1,\,1] \;\Rightarrow\; P_{ESS} = a_t \cdot P_{MAX}$",
                    r"$SoC_{t+1} = SoC_t + \frac{P_{ESS}\,\Delta t}{C_{bat}}$",
                ]),
                html.Div(style={"height": "6px", "flexShrink": "0"}),
                html.Div(id="state-vector", style={
                    "backgroundColor": "#F8FAFF",
                    "border": f"1px solid {C_BLUE}22",
                    "borderRadius": "8px", "padding": "8px 12px",
                    "fontFamily": FONT_MONO, "fontSize": "10px", "color": C_TEXT,
                    "lineHeight": "1.75",
                    "flex": "1", "minHeight": "0", "overflow": "auto",
                }),
            ]),

            card([
                card_title(6, "PPO Clipped Surrogate Objective", C_SKY),
                math_block([
                    r"$L^{CLIP}(\theta)=\mathbb{E}_t\!\left[\min\!\left("
                    r"r_t A_t,\;\mathrm{clip}(r_t,1{-}\varepsilon,1{+}\varepsilon)A_t"
                    r"\right)\right]$",
                    r"$r_t(\theta)=\frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}"
                    r"\qquad A_t = r_t - V_\phi(s_t)$",
                ]),
                html.Div(style={"height": "6px", "flexShrink": "0"}),
                dcc.Graph(id="gradient-graph", config={"displayModeBar": False},
                          style={"flex": "1", "minHeight": "0"},
                          responsive=True),
            ]),
        ]),
    ]),
])


# ─────────────────────────────────────────────────────────────────────────────
# PLAY / PAUSE
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output("loop", "disabled"),
    Output("play-pause-btn", "children"),
    Output("play-pause-btn", "style"),
    Input("play-pause-btn", "n_clicks"),
    State("loop", "disabled"),
)
def toggle(n, paused):
    base = {"color": "white", "border": "none", "padding": "7px 16px",
            "borderRadius": "7px", "cursor": "pointer", "fontWeight": "600",
            "fontSize": "11px", "fontFamily": FONT_SANS, "letterSpacing": "0.03em"}
    if n > 0:
        new_paused = not paused
        return (new_paused,
                "▶  Resume" if new_paused else "⏸  Pause",
                {**base, "backgroundColor": C_GREEN if new_paused else C_RED})
    return paused, "⏸  Pause", {**base, "backgroundColor": C_RED}


# ─────────────────────────────────────────────────────────────────────────────
# MAIN SIMULATION CALLBACK
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    [
        Output("kpi-soc",          "children"),
        Output("kpi-pv",           "children"),
        Output("kpi-uac",          "children"),
        Output("kpi-draw",         "children"),
        Output("kpi-feed",         "children"),
        Output("kpi-action",       "children"),
        Output("step-badge",       "children"),
        Output("nn-graph",         "figure"),
        Output("policy-graph",     "figure"),
        Output("power-bar",        "figure"),
        Output("reward-gauge",     "figure"),
        Output("reward-badge-div", "children"),
        Output("gradient-graph",   "figure"),
        Output("state-vector",     "children"),
        Output("soc",              "value"),
    ],
    [
        Input("loop",       "n_intervals"),
        Input("p_pv",       "value"),
        Input("p_uac",      "value"),
        Input("omega_draw", "value"),
        Input("omega_feed", "value"),
    ],
    [State("soc", "value")],
)
def update(n, p_pv, p_uac, omega_draw, omega_feed, soc):
    soc        = soc        if soc        is not None else 0.5
    p_pv       = p_pv       if p_pv       is not None else 3.0
    p_uac      = p_uac      if p_uac      is not None else 1.0
    omega_draw = omega_draw if omega_draw is not None else 0.20
    omega_feed = omega_feed if omega_feed is not None else 0.08

    mu, sigma = mock_actor_network(soc, p_pv, p_uac, omega_draw, omega_feed)

    sampled_a = float(np.clip(np.random.normal(mu, sigma), -1.0, 1.0))
    p_ess     = sampled_a * P_MAX

    p_g      = p_uac - p_pv + p_ess
    p_g_draw = max(0.0, p_g)
    p_g_feed = abs(min(0.0, p_g))

    r_eco         = omega_feed * p_g_feed - omega_draw * p_g_draw
    next_soc_raw  = soc + (p_ess * DT) / BATTERY_CAP
    penalty       = max(0.0, 0.1 - next_soc_raw) + max(0.0, next_soc_raw - 0.9)
    total_penalty = PENALTY_LAMBDA * penalty
    total_reward  = r_eco - total_penalty
    next_soc      = float(np.clip(next_soc_raw, 0.0, 1.0))

    # Mock value baseline V(s): crude estimate of expected return.
    # Positive when PV > load (surplus → likely profitable), negative when
    # grid draw is needed.  This keeps advantage centred near zero so the
    # gradient landscape agent dot traverses the full slope range.
    net_surplus = p_pv - p_uac          # positive = generation surplus
    v_s         = 0.06 * net_surplus - 0.03 * omega_draw * p_uac
    advantage   = total_reward - v_s

    if total_penalty > 0:
        badge_txt, badge_col, badge_bg = "⚠  SoC CONSTRAINT VIOLATED",         C_RED,    "#FEF2F2"
    elif p_g < -0.01:
        # Net negative GCP = exporting to grid = earning revenue
        badge_txt, badge_col, badge_bg = "✓  GRID EXPORT — EARNING REVENUE",    C_GREEN,  "#F0FDF4"
    elif p_ess < -0.01 and p_g >= -0.01:
        # Discharging but not enough to export — offsetting grid draw
        badge_txt, badge_col, badge_bg = "⇣  DISCHARGING — REDUCING GRID DRAW", C_SKY,    "#F0F9FF"
    elif p_ess > 0.01:
        badge_txt, badge_col, badge_bg = "⇡  CHARGING — STORING ENERGY",        C_AMBER,  "#FFFBEB"
    else:
        badge_txt, badge_col, badge_bg = "⊙  BALANCED — ZERO NET EXCHANGE",     C_MUTED,  C_LIGHT

    state_lines = [
        f"sₜ = [  SoC={next_soc*100:.1f}%",
        f"       P_PV={p_pv:.2f} kW",
        f"       P_UAC={p_uac:.2f} kW",
        f"       Ω_draw=${omega_draw:.2f}",
        f"       Ω_feed=${omega_feed:.2f}  ]",
        f"",
        f"aₜ  = {sampled_a:+.4f}  →  P_ESS = {p_ess:+.3f} kW",
        f"μ   = {mu:+.4f}    σ  = {sigma:.4f}",
    ]

    return (
        f"{next_soc*100:.1f}%",
        f"{p_pv:.2f} kW",
        f"{p_uac:.2f} kW",
        f"${omega_draw:.2f}/kWh",
        f"${omega_feed:.2f}/kWh",
        f"{p_ess:+.2f} kW",
        f"Step {n}  ·  Δt = {DT} h  ·  P_MAX = {P_MAX} kW",
        build_nn_figure(mu, sigma),
        build_policy_figure(mu, sigma, sampled_a),
        build_power_bar(p_pv, p_uac, p_ess, p_g),
        build_reward_gauge(total_reward, r_eco, total_penalty),
        badge(badge_txt, badge_col, badge_bg),
        build_gradient_ascent(advantage),
        html.Pre("\n".join(state_lines),
                 style={"margin": "0", "fontSize": "10px",
                        "fontFamily": FONT_MONO, "color": C_TEXT,
                        "lineHeight": "1.75"}),
        next_soc,
    )


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8050)