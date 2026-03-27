import dash
from dash import dcc, html
from dash.dependencies import Input, Output, State
import plotly.graph_objects as go
import numpy as np
from scipy.stats import norm

# Initialize Dash with MathJax for LaTeX rendering
app = dash.Dash(__name__, external_scripts=[
    "https://cdnjs.cloudflare.com/ajax/libs/mathjax/2.7.5/MathJax.js?config=TeX-MML-AM_CHTML"])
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
    # PPO-rp safety boundaries learned behavior
    if soc > 0.8 and ideal_mu > 0: ideal_mu *= 0.1
    if soc < 0.2 and ideal_mu < 0: ideal_mu *= 0.1
    mu = float(np.clip(ideal_mu, -1.0, 1.0))
    sigma = float(np.clip(0.02 + 0.15 * (0.5 - abs(soc - 0.5)) * 2, 0.01, 0.5))
    return mu, sigma


# --- COMPACT NEURAL NETWORK VISUALIZER ---
def create_nn_figure(mu, sigma):
    fig = go.Figure()

    # Layer coordinates
    x_in, x_hid, x_out = 0, 1, 2
    y_in = [5, 4, 3, 2, 1, 0]
    y_hid = [4, 3, 2, 1]
    y_out = [3, 2]

    # Draw Edges (Faded)
    for y1 in y_in:
        for y2 in y_hid:
            fig.add_trace(
                go.Scatter(x=[x_in, x_hid], y=[y1, y2], mode='lines', line=dict(color='rgba(150,150,150,0.2)', width=1),
                           hoverinfo='none'))
    for y1 in y_hid:
        for y2 in y_out:
            fig.add_trace(go.Scatter(x=[x_hid, x_out], y=[y1, y2], mode='lines',
                                     line=dict(color='rgba(150,150,150,0.4)', width=1.5), hoverinfo='none'))

    # Draw Nodes
    fig.add_trace(
        go.Scatter(x=[x_in] * 6, y=y_in, mode='markers', marker=dict(size=14, color='#3498db'), name="State Input"))
    fig.add_trace(
        go.Scatter(x=[x_hid] * 4, y=y_hid, mode='markers', marker=dict(size=16, color='#95a5a6'), name="Hidden"))
    fig.add_trace(
        go.Scatter(x=[x_out] * 2, y=y_out, mode='markers', marker=dict(size=20, color='#8e44ad'), name="Output"))

    # Explicit Output Annotations (Prevents clipping)
    fig.add_annotation(x=2.1, y=3, text=f"μ = {mu:+.2f}", showarrow=False,
                       font=dict(size=14, color="black", family="Arial"), xanchor="left")
    fig.add_annotation(x=2.1, y=2, text=f"σ = {sigma:.2f}", showarrow=False,
                       font=dict(size=14, color="black", family="Arial"), xanchor="left")
    fig.add_annotation(x=0, y=5.8, text="State (s_t)", showarrow=False, font=dict(size=12, color="gray"))
    fig.add_annotation(x=1, y=4.8, text="MLP", showarrow=False, font=dict(size=12, color="gray"))
    fig.add_annotation(x=2, y=3.8, text="Policy Params", showarrow=False, font=dict(size=12, color="gray"))

    fig.update_layout(
        margin=dict(l=10, r=80, t=10, b=10),  # Extra right margin for text
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.2, 2.8]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.5, 6.5]),
        showlegend=False, height=160, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)"
    )
    return fig


# --- REUSABLE CSS STYLES ---
CARD_STYLE = {'backgroundColor': 'white', 'padding': '15px', 'borderRadius': '8px',
              'boxShadow': '0 2px 5px rgba(0,0,0,0.05)', 'marginBottom': '15px'}
HEADER_STYLE = {'marginTop': '0', 'color': '#2c3e50', 'fontSize': '16px', 'borderBottom': '1px solid #eee',
                'paddingBottom': '8px'}

# --- APP LAYOUT ---
app.layout = html.Div(
    style={'fontFamily': 'Segoe UI, Arial, sans-serif', 'backgroundColor': '#f8f9fa', 'minHeight': '100vh',
           'padding': '20px', 'boxSizing': 'border-box'}, children=[

        # TOP NAVIGATION BAR
        html.Div(style={'display': 'flex', 'justifyContent': 'space-between', 'alignItems': 'center',
                        'backgroundColor': '#2c3e50', 'padding': '15px 25px', 'borderRadius': '8px',
                        'marginBottom': '20px', 'color': 'white', 'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'}, children=[
            html.H2("Continuous Deep Reinforcement Learning (PPO-rp) Dashboard",
                    style={'margin': '0', 'fontWeight': '500', 'fontSize': '22px'}),
            html.Button('Pause / Play Simulation', id='play-pause-btn', n_clicks=0,
                        style={'backgroundColor': '#e74c3c', 'color': 'white', 'border': 'none', 'padding': '10px 20px',
                               'borderRadius': '5px', 'cursor': 'pointer', 'fontWeight': 'bold', 'fontSize': '14px',
                               'transition': '0.3s'})
        ]),

        dcc.Interval(id='simulation-loop', interval=1500, n_intervals=0, disabled=False),

        # 3-COLUMN MAIN LAYOUT
        html.Div(style={'display': 'flex', 'gap': '20px'}, children=[

            # COLUMN 1: ENVIRONMENT (25%)
            html.Div(style={'width': '25%', 'display': 'flex', 'flexDirection': 'column'}, children=[
                html.Div(style=CARD_STYLE, children=[
                    html.H4("1. Microgrid State Formulation", style=HEADER_STYLE),
                    dcc.Markdown(
                        r'''$s_t = [SoC_t, P_{PV,t}, P_{UAC,t}, P_{EV,t}, \Omega_{draw,t}, \Omega_{feed,t}]$''',
                        mathjax=True, style={'fontSize': '14px', 'textAlign': 'center'})
                ]),
                html.Div(style=CARD_STYLE, children=[
                    html.H4("Live Sensors & Markets", style=HEADER_STYLE),
                    html.Div(id='soc-label', style={'fontWeight': 'bold', 'color': '#2980b9', 'marginBottom': '5px',
                                                    'fontSize': '14px'}),
                    dcc.Slider(id='soc', min=0.0, max=1.0, step=0.01, value=0.5, marks={0: '0%', 1: '100%'}),

                    html.Label("PV Generation (kW):",
                               style={'fontWeight': 'bold', 'marginTop': '15px', 'display': 'block',
                                      'fontSize': '13px'}),
                    dcc.Slider(id='p_pv', min=0.0, max=5.0, step=0.1, value=3.0, marks={0: '0', 5: '5'}),

                    html.Label("Household Load (kW):",
                               style={'fontWeight': 'bold', 'marginTop': '15px', 'display': 'block',
                                      'fontSize': '13px'}),
                    dcc.Slider(id='p_uac', min=0.0, max=5.0, step=0.1, value=1.0, marks={0: '0', 5: '5'}),

                    html.Label("Grid Draw Price ($/kWh):",
                               style={'fontWeight': 'bold', 'marginTop': '15px', 'display': 'block',
                                      'fontSize': '13px'}),
                    dcc.Slider(id='omega_draw', min=0.05, max=0.50, step=0.01, value=0.20,
                               marks={0.05: '$0.05', 0.5: '$0.50'}),

                    html.Label("Grid Feed Price ($/kWh):",
                               style={'fontWeight': 'bold', 'marginTop': '15px', 'display': 'block',
                                      'fontSize': '13px'}),
                    dcc.Slider(id='omega_feed', min=0.01, max=0.20, step=0.01, value=0.08,
                               marks={0.01: '$0.01', 0.2: '$0.20'}),
                ])
            ]),

            # COLUMN 2: ACTOR NETWORK & POLICY (40%)
            html.Div(style={'width': '40%', 'display': 'flex', 'flexDirection': 'column'}, children=[
                html.Div(style=CARD_STYLE, children=[
                    html.H4("2. Actor Neural Network (Forward Pass)", style=HEADER_STYLE),
                    dcc.Graph(id='nn-graph', config={'displayModeBar': False})
                ]),
                html.Div(style=CARD_STYLE, children=[
                    html.H4("Gaussian Policy & Sampling", style=HEADER_STYLE),
                    dcc.Markdown(r'''
                $\pi_\theta(a_t|s_t) = \frac{1}{\sigma_t\sqrt{2\pi}} \exp \left( -\frac{(a_t - \mu_t)^2}{2\sigma_t^2} \right)$  
                Action Sampling: $\quad a_t \sim \mathcal{N}(\mu_t, \sigma_t^2)$
                ''', mathjax=True, style={'fontSize': '13px', 'textAlign': 'center', 'marginBottom': '10px'}),
                    dcc.Graph(id='policy-graph', config={'displayModeBar': False})
                ])
            ]),

            # COLUMN 3: PHYSICS & REWARD (35%)
            html.Div(style={'width': '35%', 'display': 'flex', 'flexDirection': 'column'}, children=[
                html.Div(style=CARD_STYLE, children=[
                    html.H4("3. Grid Connection Point (GCP) Physics", style=HEADER_STYLE),
                    dcc.Markdown(r'''$P_{GCP,t} = P_{UAC,t} - P_{PV,t} + (a_t \times P_{MAX})$''', mathjax=True,
                                 style={'fontSize': '13px', 'textAlign': 'center', 'marginBottom': '10px'}),
                    dcc.Graph(id='power-bar', config={'displayModeBar': False})
                ]),
                html.Div(style=CARD_STYLE, children=[
                    html.H4("4. Constrained Reward (PPO-rp)", style=HEADER_STYLE),
                    dcc.Markdown(r'''
                **Economic:** $r_{eco} = \Omega_{feed}P_{G,F} - \Omega_{draw}P_{G,D}$  
                **Penalty:** $\Psi_t = \max(0, 0.1 - SoC_{t+1}) + \max(0, SoC_{t+1} - 0.9)$  
                **Total Reward:** $r_t = r_{eco} - \lambda\Psi_t$
                ''', mathjax=True, style={'fontSize': '13px', 'lineHeight': '1.5', 'backgroundColor': '#f9f9f9',
                                          'padding': '10px', 'borderRadius': '5px'}),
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
                                    'fontWeight': 'bold', 'fontSize': '14px'}
    return is_disabled, "⏸ Pause Simulation", {'backgroundColor': '#e74c3c', 'color': 'white', 'border': 'none',
                                               'padding': '10px 20px', 'borderRadius': '5px', 'cursor': 'pointer',
                                               'fontWeight': 'bold', 'fontSize': '14px'}


@app.callback(
    [Output('nn-graph', 'figure'),
     Output('policy-graph', 'figure'),
     Output('power-bar', 'figure'),
     Output('reward-indicator', 'figure'),
     Output('soc', 'value'),
     Output('soc-label', 'children')],
    [Input('simulation-loop', 'n_intervals'),
     Input('p_pv', 'value'),
     Input('p_uac', 'value'),
     Input('omega_draw', 'value'),
     Input('omega_feed', 'value')],
    [State('soc', 'value')]
)
def update_dashboard(n_intervals, p_pv, p_uac, omega_draw, omega_feed, current_soc):
    # 1. Actor Network
    mu, sigma = mock_actor_network(current_soc, p_pv, p_uac, omega_draw, omega_feed)
    fig_nn = create_nn_figure(mu, sigma)

    # 2. Policy & Sampling
    x_axis = np.linspace(-1.5, 1.5, 400)
    y_axis = norm.pdf(x_axis, mu, sigma)
    sampled_a_clipped = np.clip(np.random.normal(mu, sigma), -1.0, 1.0)

    fig_policy = go.Figure()
    fig_policy.add_trace(go.Scatter(x=x_axis, y=y_axis, mode='lines', line=dict(color='#8e44ad', width=3)))
    fig_policy.add_trace(
        go.Scatter(x=[sampled_a_clipped, sampled_a_clipped], y=[0, norm.pdf(sampled_a_clipped, mu, sigma)],
                   mode='lines+markers', name='Sampled Action',
                   line=dict(color='#e74c3c', width=2, dash='dash'), marker=dict(size=10, symbol='diamond')))
    fig_policy.update_layout(margin=dict(l=30, r=20, t=10, b=30), height=220, showlegend=False,
                             xaxis_title="Continuous Action [-1.0 to 1.0]", yaxis_title="Density",
                             plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    fig_policy.update_xaxes(showgrid=True, gridcolor='#eee')
    fig_policy.update_yaxes(showgrid=True, gridcolor='#eee')

    # 3. Physics & Power Bar
    p_ess = sampled_a_clipped * P_MAX
    p_g = p_uac - p_pv + p_ess

    fig_power = go.Figure(data=[go.Bar(x=['PV (Gen)', 'UAC (Load)', 'ESS (Action)', 'GCP (Grid)'],
                                       y=[p_pv, -p_uac, p_ess, p_g],
                                       marker_color=['#f1c40f', '#e67e22', '#3498db', '#34495e'],
                                       text=[f"{v:+.2f}" for v in [p_pv, -p_uac, p_ess, p_g]], textposition='auto')])
    fig_power.update_layout(margin=dict(l=30, r=20, t=10, b=30), height=200, plot_bgcolor="rgba(0,0,0,0)",
                            paper_bgcolor="rgba(0,0,0,0)")
    fig_power.update_yaxes(showgrid=True, gridcolor='#eee')

    # 4. Feedback & Reward
    p_g_draw = max(0, p_g)
    p_g_feed = abs(min(0, p_g))
    r_eco = (omega_feed * p_g_feed) - (omega_draw * p_g_draw)

    next_soc = current_soc + ((p_ess * DT) / BATTERY_CAPACITY)
    penalty = max(0, 0.1 - next_soc) + max(0, next_soc - 0.9)
    total_penalty = PENALTY_LAMBDA * penalty
    total_reward = r_eco - total_penalty

    next_soc_clipped = np.clip(next_soc, 0.0, 1.0)
    soc_label = f"Battery State of Charge (Auto): {next_soc_clipped * 100:.1f}%"

    fig_reward = go.Figure(go.Indicator(
        mode="gauge+number", value=total_reward, number={'valueformat': '.3f'},
        gauge={'axis': {'range': [-2, 0.5]},
               'bar': {'color': "#27ae60" if total_reward > -0.05 else "#e74c3c"},
               'bgcolor': "white", 'borderwidth': 2, 'bordercolor': "gray",
               'steps': [{'range': [-2, -0.5], 'color': "rgba(231, 76, 60, 0.2)"},
                         {'range': [-0.5, 0.5], 'color': "rgba(46, 204, 113, 0.2)"}]}
    ))
    fig_reward.update_layout(margin=dict(l=20, r=20, t=20, b=10), height=180, paper_bgcolor="rgba(0,0,0,0)")

    return fig_nn, fig_policy, fig_power, fig_reward, next_soc_clipped, soc_label


if __name__ == '__main__':
    app.run(debug=True)