import dash
from dash import dcc, html
from dash.dependencies import Input, Output, State
import plotly.graph_objects as go
import numpy as np
from scipy.stats import norm

# Initialize Dash with FontAwesome for icons
FA_STYLESHEET = "https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css"
app = dash.Dash(__name__, external_stylesheets=[FA_STYLESHEET])
app.title = "PPO-rp Microgrid Agent Dashboard"

# System Constants
P_MAX = 2.5
BATTERY_CAPACITY = 5.0
DT = 0.25
PENALTY_LAMBDA = 100


# --- MOCK ACTOR NETWORK LOGIC ---
def mock_actor_network(soc, p_pv, p_uac, omega_draw, omega_feed):
    net_load = p_uac - p_pv
    ideal_mu = -net_load / P_MAX
    if soc > 0.8 and ideal_mu > 0: ideal_mu *= 0.1
    if soc < 0.2 and ideal_mu < 0: ideal_mu *= 0.1
    mu = float(np.clip(ideal_mu, -1.0, 1.0))
    sigma = float(np.clip(0.02 + 0.15 * (0.5 - abs(soc - 0.5)) * 2, 0.01, 0.5))
    return mu, sigma


# --- NEURAL NETWORK VISUALIZER ---
def create_nn_figure(mu, sigma):
    fig = go.Figure()
    x_in, x_hid, x_out = 0, 1, 2
    y_in, y_hid, y_out = [5, 4, 3, 2, 1, 0], [4, 3, 2, 1], [3, 2]

    for y1 in y_in:
        for y2 in y_hid:
            fig.add_trace(
                go.Scatter(x=[x_in, x_hid], y=[y1, y2], mode='lines', line=dict(color='rgba(150,150,150,0.2)', width=1),
                           hoverinfo='none'))
    for y1 in y_hid:
        for y2 in y_out:
            fig.add_trace(go.Scatter(x=[x_hid, x_out], y=[y1, y2], mode='lines',
                                     line=dict(color='rgba(150,150,150,0.4)', width=1.5), hoverinfo='none'))

    fig.add_trace(go.Scatter(x=[x_in] * 6, y=y_in, mode='markers', marker=dict(size=12, color='#3498db'), name="State"))
    fig.add_trace(
        go.Scatter(x=[x_hid] * 4, y=y_hid, mode='markers', marker=dict(size=14, color='#95a5a6'), name="Hidden"))
    fig.add_trace(
        go.Scatter(x=[x_out] * 2, y=y_out, mode='markers', marker=dict(size=18, color='#8e44ad'), name="Output"))

    fig.add_annotation(x=2.1, y=3, text=f"μ = {mu:+.2f}", showarrow=False, font=dict(size=13, color="black"),
                       xanchor="left")
    fig.add_annotation(x=2.1, y=2, text=f"σ = {sigma:.2f}", showarrow=False, font=dict(size=13, color="black"),
                       xanchor="left")

    fig.update_layout(
        margin=dict(l=10, r=60, t=10, b=10),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.2, 2.8]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.5, 6.5]),
        showlegend=False, height=140, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)"
    )
    return fig


# --- REUSABLE UI COMPONENTS ---
CARD_STYLE = {'backgroundColor': 'white', 'padding': '15px', 'borderRadius': '8px',
              'boxShadow': '0 2px 5px rgba(0,0,0,0.05)', 'marginBottom': '15px'}
HEADER_STYLE = {'marginTop': '0', 'color': '#2c3e50', 'fontSize': '15px', 'borderBottom': '1px solid #eee',
                'paddingBottom': '8px', 'fontWeight': 'bold'}


def kpi_card(icon_class, title, id_name, color, is_action=False):
    bg_color = color if is_action else 'white'
    text_color = 'white' if is_action else '#2c3e50'
    icon_color = 'white' if is_action else color

    return html.Div(style={'flex': '1', 'backgroundColor': bg_color, 'padding': '15px', 'borderRadius': '8px',
                           'boxShadow': '0 2px 4px rgba(0,0,0,0.1)', 'display': 'flex', 'alignItems': 'center',
                           'gap': '15px'}, children=[
        html.Div(html.I(className=icon_class), style={'fontSize': '28px', 'color': icon_color,
                                                      'backgroundColor': 'rgba(0,0,0,0.05)' if not is_action else 'rgba(255,255,255,0.2)',
                                                      'padding': '12px', 'borderRadius': '50%'}),
        html.Div([
            html.Div(title, style={'fontSize': '12px', 'color': text_color, 'opacity': '0.8', 'fontWeight': 'bold',
                                   'textTransform': 'uppercase'}),
            html.Div(id=id_name, style={'fontSize': '20px', 'fontWeight': 'bold', 'color': text_color})
        ])
    ])


# --- APP LAYOUT ---
app.layout = html.Div(
    style={'fontFamily': 'Segoe UI, Arial, sans-serif', 'backgroundColor': '#eef2f5', 'minHeight': '100vh',
           'padding': '20px', 'boxSizing': 'border-box'}, children=[

        # TOP HEADER
        html.Div(style={'display': 'flex', 'justifyContent': 'space-between', 'alignItems': 'center',
                        'marginBottom': '15px'}, children=[
            html.H2(html.Span(["PPO-rp Microgrid Agent ", html.Span("Live Simulation", style={'color': '#e74c3c'})]),
                    style={'margin': '0', 'color': '#2c3e50'}),
            html.Button('⏸ Pause Simulation', id='play-pause-btn', n_clicks=0,
                        style={'backgroundColor': '#e74c3c', 'color': 'white', 'border': 'none', 'padding': '10px 20px',
                               'borderRadius': '5px', 'cursor': 'pointer', 'fontWeight': 'bold'})
        ]),

        dcc.Interval(id='simulation-loop', interval=1500, n_intervals=0, disabled=False),

        # ROW 1: KPI METRIC CARDS
        html.Div(style={'display': 'flex', 'gap': '15px', 'marginBottom': '20px'}, children=[
            kpi_card("fas fa-battery-half", "Battery SoC", "kpi-soc", "#27ae60"),
            kpi_card("fas fa-solar-panel", "PV Generation", "kpi-pv", "#f39c12"),
            kpi_card("fas fa-home", "Household Load", "kpi-uac", "#e67e22"),
            kpi_card("fas fa-plug", "Grid Draw Price", "kpi-draw", "#c0392b"),
            kpi_card("fas fa-hand-holding-dollar", "Grid Feed Price", "kpi-feed", "#2980b9"),
            kpi_card("fas fa-microchip", "AI Action Taken", "kpi-action", "#8e44ad", is_action=True),
        ]),

        # ROW 2: 3-COLUMN MAIN LAYOUT
        html.Div(style={'display': 'flex', 'gap': '20px'}, children=[

            # COLUMN 1: ENVIRONMENT SLIDERS & MATH
            html.Div(style={'width': '25%', 'display': 'flex', 'flexDirection': 'column'}, children=[
                html.Div(style=CARD_STYLE, children=[
                    html.H4("Live Environment Sensors", style=HEADER_STYLE),
                    dcc.Slider(id='soc', min=0.0, max=1.0, step=0.01, value=0.5,
                               tooltip={"placement": "bottom", "always_visible": False}),
                    html.Label("PV Generation (kW):",
                               style={'fontWeight': 'bold', 'marginTop': '10px', 'display': 'block',
                                      'fontSize': '12px'}),
                    dcc.Slider(id='p_pv', min=0.0, max=5.0, step=0.1, value=3.0),
                    html.Label("Household Load (kW):",
                               style={'fontWeight': 'bold', 'marginTop': '10px', 'display': 'block',
                                      'fontSize': '12px'}),
                    dcc.Slider(id='p_uac', min=0.0, max=5.0, step=0.1, value=1.0),
                    html.Label("Grid Draw Price ($/kWh):",
                               style={'fontWeight': 'bold', 'marginTop': '10px', 'display': 'block',
                                      'fontSize': '12px'}),
                    dcc.Slider(id='omega_draw', min=0.05, max=0.50, step=0.01, value=0.20),
                    html.Label("Grid Feed Price ($/kWh):",
                               style={'fontWeight': 'bold', 'marginTop': '10px', 'display': 'block',
                                      'fontSize': '12px'}),
                    dcc.Slider(id='omega_feed', min=0.01, max=0.20, step=0.01, value=0.08),
                ]),
                html.Div(style=CARD_STYLE, children=[
                    html.H4("State & Reward Math", style=HEADER_STYLE),
                    # Note: Left-aligned to prevent Markdown from rendering as a code block
                    dcc.Markdown(r"""
**State Space:** $s_t = [SoC_t, P_{PV,t}, P_{UAC,t}, P_{EV,t}, \Omega_{draw}, \Omega_{feed}]$

**Economic Reward:** $r_{eco} = \Omega_{feed}P_{G,F} - \Omega_{draw}P_{G,D}$

**Boundary Penalty:** $\Psi_t = \max(0, 0.1 - SoC_{t+1}) + \max(0, SoC_{t+1} - 0.9)$

**Total Agent Reward:** $r_t = r_{eco} - \lambda\Psi_t$
""", mathjax=True, style={'fontSize': '13px', 'lineHeight': '1.5'})
                ])
            ]),

            # COLUMN 2: ACTOR NETWORK & POLICY
            html.Div(style={'width': '35%', 'display': 'flex', 'flexDirection': 'column'}, children=[
                html.Div(style=CARD_STYLE, children=[
                    html.H4("Actor Neural Network", style=HEADER_STYLE),
                    dcc.Graph(id='nn-graph', config={'displayModeBar': False})
                ]),
                html.Div(style=CARD_STYLE, children=[
                    html.H4("Gaussian Policy & Action Sampling", style=HEADER_STYLE),
                    dcc.Markdown(r"""
**Probability Density Function:** $\pi_\theta(a_t|s_t) = \frac{1}{\sigma_t\sqrt{2\pi}} \exp \left( -\frac{(a_t - \mu_t)^2}{2\sigma_t^2} \right)$

**Action Sampling:** $a_t \sim \mathcal{N}(\mu_t, \sigma_t^2)$
""", mathjax=True, style={'fontSize': '13px', 'lineHeight': '1.5', 'textAlign': 'center'}),
                    dcc.Graph(id='policy-graph', config={'displayModeBar': False})
                ])
            ]),

            # COLUMN 3: PHYSICS & REWARD
            html.Div(style={'width': '40%', 'display': 'flex', 'flexDirection': 'column'}, children=[
                html.Div(style=CARD_STYLE, children=[
                    html.H4("Grid Connection Point (GCP) Physics", style=HEADER_STYLE),
                    dcc.Markdown(r"""
**Power Balance Equation:** $P_{GCP,t} = P_{UAC,t} - P_{PV,t} + (a_t \times P_{MAX})$
""", mathjax=True, style={'fontSize': '13px', 'textAlign': 'center'}),
                    dcc.Graph(id='power-bar', config={'displayModeBar': False})
                ]),
                html.Div(style=CARD_STYLE, children=[
                    html.H4("Agent Step Reward (PPO-rp)", style=HEADER_STYLE),
                    dcc.Graph(id='reward-indicator', config={'displayModeBar': False})
                ])
            ])
        ])
    ])


# --- CALLBACKS ---
@app.callback(
    Output('simulation-loop', 'disabled'),
    Output('play-pause-btn', 'children'),
    Output('play-pause-btn', 'style'),
    Input('play-pause-btn', 'n_clicks'),
    State('simulation-loop', 'disabled')
)
def toggle_simulation(n_clicks, is_disabled):
    if n_clicks > 0:
        disabled = not is_disabled
        btn_text = "▶ Resume Simulation" if disabled else "⏸ Pause Simulation"
        btn_color = "#27ae60" if disabled else "#e74c3c"
        return disabled, btn_text, {'backgroundColor': btn_color, 'color': 'white', 'border': 'none',
                                    'padding': '10px 20px', 'borderRadius': '5px', 'cursor': 'pointer',
                                    'fontWeight': 'bold'}
    return is_disabled, "⏸ Pause Simulation", {'backgroundColor': '#e74c3c', 'color': 'white', 'border': 'none',
                                               'padding': '10px 20px', 'borderRadius': '5px', 'cursor': 'pointer',
                                               'fontWeight': 'bold'}


@app.callback(
    [Output('kpi-soc', 'children'), Output('kpi-pv', 'children'), Output('kpi-uac', 'children'),
     Output('kpi-draw', 'children'), Output('kpi-feed', 'children'), Output('kpi-action', 'children'),
     Output('nn-graph', 'figure'), Output('policy-graph', 'figure'), Output('power-bar', 'figure'),
     Output('reward-indicator', 'figure'), Output('soc', 'value')],
    [Input('simulation-loop', 'n_intervals'),
     Input('p_pv', 'value'), Input('p_uac', 'value'),
     Input('omega_draw', 'value'), Input('omega_feed', 'value')],
    [State('soc', 'value')]
)
def update_dashboard(n_intervals, p_pv, p_uac, omega_draw, omega_feed, current_soc):
    kpi_pv = f"{p_pv:.1f} kW"
    kpi_uac = f"{p_uac:.1f} kW"
    kpi_draw = f"${omega_draw:.2f}"
    kpi_feed = f"${omega_feed:.2f}"

    mu, sigma = mock_actor_network(current_soc, p_pv, p_uac, omega_draw, omega_feed)
    fig_nn = create_nn_figure(mu, sigma)

    x_axis = np.linspace(-1.5, 1.5, 400)
    y_axis = norm.pdf(x_axis, mu, sigma)
    sampled_a_clipped = np.clip(np.random.normal(mu, sigma), -1.0, 1.0)

    p_ess = sampled_a_clipped * P_MAX
    kpi_action = f"{p_ess:+.2f} kW"

    fig_policy = go.Figure()
    fig_policy.add_trace(go.Scatter(x=x_axis, y=y_axis, mode='lines', line=dict(color='#8e44ad', width=3)))
    fig_policy.add_trace(
        go.Scatter(x=[sampled_a_clipped, sampled_a_clipped], y=[0, norm.pdf(sampled_a_clipped, mu, sigma)],
                   mode='lines+markers', line=dict(color='#e74c3c', width=2, dash='dash'),
                   marker=dict(size=10, symbol='diamond')))
    fig_policy.update_layout(margin=dict(l=30, r=20, t=10, b=30), height=180, showlegend=False,
                             xaxis_title="Action Space", yaxis_title="Density", plot_bgcolor="white")

    p_g = p_uac - p_pv + p_ess

    fig_power = go.Figure(data=[go.Bar(x=['PV', 'UAC', 'ESS', 'GCP'], y=[p_pv, -p_uac, p_ess, p_g],
                                       marker_color=['#f39c12', '#e67e22', '#8e44ad', '#34495e'],
                                       text=[f"{v:+.2f}" for v in [p_pv, -p_uac, p_ess, p_g]], textposition='auto')])
    fig_power.update_layout(margin=dict(l=30, r=20, t=10, b=30), height=180, plot_bgcolor="white")

    p_g_draw, p_g_feed = max(0, p_g), abs(min(0, p_g))
    r_eco = (omega_feed * p_g_feed) - (omega_draw * p_g_draw)

    next_soc = current_soc + ((p_ess * DT) / BATTERY_CAPACITY)
    penalty = max(0, 0.1 - next_soc) + max(0, next_soc - 0.9)
    total_penalty = PENALTY_LAMBDA * penalty
    total_reward = r_eco - total_penalty

    next_soc_clipped = np.clip(next_soc, 0.0, 1.0)
    kpi_soc = f"{next_soc_clipped * 100:.1f}%"

    fig_reward = go.Figure(go.Indicator(
        mode="gauge+number", value=total_reward, number={'valueformat': '.3f'},
        title={'text': f"Eco: ${r_eco:.3f} | Pen: -{total_penalty:.2f}", 'font': {'size': 12, 'color': 'gray'}},
        gauge={'axis': {'range': [-2, 0.5]},
               'bar': {'color': "#27ae60" if total_reward > -0.05 else "#c0392b"},
               'steps': [{'range': [-2, -0.5], 'color': "#fadbd8"}, {'range': [-0.5, 0.5], 'color': "#d5f5e3"}]}
    ))
    fig_reward.update_layout(margin=dict(l=20, r=20, t=10, b=10), height=150)

    return kpi_soc, kpi_pv, kpi_uac, kpi_draw, kpi_feed, kpi_action, fig_nn, fig_policy, fig_power, fig_reward, next_soc_clipped


if __name__ == '__main__':
    app.run(debug=True)