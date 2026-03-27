import dash
from dash import dcc, html
from dash.dependencies import Input, Output
import plotly.graph_objects as go
import numpy as np
from scipy.stats import norm

# Initialize the Dash app
app = dash.Dash(__name__)
app.title = "PPO-rp Microgrid Agent Visualizer"

# System Constants (Based on your thesis parameters)
P_MAX = 2.5  # Max ESS Power in kW
BATTERY_CAPACITY = 5.0  # kWh
DT = 0.25  # 15 minute time step (in hours)
PENALTY_LAMBDA = 100  # Multiplier for boundary violations

# App Layout
app.layout = html.Div(style={'fontFamily': 'Arial, sans-serif', 'padding': '20px'}, children=[
    html.H1("Deep Reinforcement Learning (PPO-rp) for HEMS Dispatch"),
    html.P("Interactive visualization of the policy distribution, physical power balancing, and reward calculation."),

    html.Div(style={'display': 'flex', 'gap': '20px'}, children=[

        # LEFT COLUMN: Inputs
        html.Div(style={'width': '30%', 'padding': '20px', 'backgroundColor': '#f8f9fa', 'borderRadius': '10px'},
                 children=[
                     html.H3("1. Environmental State (s_t)"),

                     html.Label("Battery SoC (0.1 to 0.9):"),
                     dcc.Slider(id='soc', min=0.1, max=0.9, step=0.05, value=0.5,
                                marks={0.1: '10%', 0.5: '50%', 0.9: '90%'}),

                     html.Label("PV Generation (kW):"),
                     dcc.Slider(id='p_pv', min=0.0, max=5.0, step=0.1, value=3.0, marks={0: '0', 5: '5'}),

                     html.Label("Household Load (UAC) (kW):"),
                     dcc.Slider(id='p_uac', min=0.0, max=5.0, step=0.1, value=1.0, marks={0: '0', 5: '5'}),

                     html.Label("Grid Draw Price ($/kWh):"),
                     dcc.Slider(id='omega_draw', min=0.05, max=0.50, step=0.01, value=0.20, marks={0.2: '$0.20'}),

                     html.Label("Grid Feed Revenue ($/kWh):"),
                     dcc.Slider(id='omega_feed', min=0.01, max=0.20, step=0.01, value=0.08, marks={0.08: '$0.08'}),

                     html.Hr(),
                     html.H3("2. Actor Network Output"),
                     html.P("What the neural network decides based on the state above:", style={'fontSize': '12px'}),

                     html.Label("Mean (μ) [-1.0 to 1.0]:"),
                     dcc.Slider(id='mu', min=-1.0, max=1.0, step=0.05, value=0.8,
                                marks={-1: 'Discharge', 0: 'Idle', 1: 'Charge'}),

                     html.Label("Std Deviation (σ) [0.01 to 0.5]:"),
                     dcc.Slider(id='sigma', min=0.01, max=0.5, step=0.01, value=0.1,
                                marks={0.01: 'Certain', 0.5: 'Uncertain'}),

                     html.Hr(),
                     html.Button('Resample Action', id='resample-btn', n_clicks=0,
                                 style={'width': '100%', 'padding': '10px'})
                 ]),

        # RIGHT COLUMN: Visualizations
        html.Div(style={'width': '70%'}, children=[
            # Row 1: The Policy Distribution
            dcc.Graph(id='policy-graph'),

            # Row 2: Physical Power Balance and Reward
            html.Div(style={'display': 'flex', 'gap': '10px'}, children=[
                html.Div(dcc.Graph(id='power-bar'), style={'width': '50%'}),
                html.Div(dcc.Graph(id='reward-indicator'), style={'width': '50%'})
            ])
        ])
    ])
])


# Callbacks to update graphs based on inputs
@app.callback(
    [Output('policy-graph', 'figure'),
     Output('power-bar', 'figure'),
     Output('reward-indicator', 'figure')],
    [Input('soc', 'value'),
     Input('p_pv', 'value'),
     Input('p_uac', 'value'),
     Input('omega_draw', 'value'),
     Input('omega_feed', 'value'),
     Input('mu', 'value'),
     Input('sigma', 'value'),
     Input('resample-btn', 'n_clicks')]
)
def update_dashboard(soc, p_pv, p_uac, omega_draw, omega_feed, mu, sigma, n_clicks):
    # 1. Generate the Gaussian Policy Curve
    x_axis = np.linspace(-1.5, 1.5, 500)
    y_axis = norm.pdf(x_axis, mu, sigma)

    # 2. Sample an action (seeded by n_clicks so the button works)
    np.random.seed(n_clicks)
    sampled_a = np.random.normal(mu, sigma)
    sampled_a_clipped = np.clip(sampled_a, -1.0, 1.0)  # Network clips action to physical limits

    # Policy Graph
    fig_policy = go.Figure()
    fig_policy.add_trace(
        go.Scatter(x=x_axis, y=y_axis, mode='lines', name='Probability Density', line=dict(color='blue', width=3)))
    fig_policy.add_trace(
        go.Scatter(x=[sampled_a_clipped, sampled_a_clipped], y=[0, norm.pdf(sampled_a_clipped, mu, sigma)],
                   mode='lines+markers', name=f'Sampled Action: {sampled_a_clipped:.2f}',
                   line=dict(color='red', width=3, dash='dash'), marker=dict(size=10)))
    fig_policy.update_layout(title="Continuous Policy Distribution π(a|s)", xaxis_title="Action Space (a_t)",
                             yaxis_title="Probability Density",
                             shapes=[dict(type="rect", x0=-1, x1=1, y0=0, y1=max(y_axis) * 1.1, fillcolor="LightGreen",
                                          opacity=0.2, layer="below", line_width=0)])

    # 3. Physical Translation
    p_ess = sampled_a_clipped * P_MAX
    p_g = p_uac - p_pv + p_ess  # Grid balance calculation

    power_colors = ['orange', 'red', 'blue', 'purple']
    power_values = [p_pv, p_uac, p_ess, p_g]
    power_labels = ['PV Generation', 'UAC Demand', 'ESS Setpoint', 'Grid Balance (P_G)']

    fig_power = go.Figure(data=[go.Bar(x=power_labels, y=power_values, marker_color=power_colors)])
    fig_power.update_layout(title="Physical GCP Balancing (kW)", yaxis_title="Power (kW)")

    # 4. Reward Calculation
    p_g_draw = max(0, p_g)
    p_g_feed = abs(min(0, p_g))

    # Economic Reward
    r_eco = (omega_feed * p_g_feed) - (omega_draw * p_g_draw)

    # Penalty Check
    energy_change_kwh = p_ess * DT
    next_soc = soc + (energy_change_kwh / BATTERY_CAPACITY)
    penalty = max(0, 0.1 - next_soc) + max(0, next_soc - 0.9)
    total_penalty = PENALTY_LAMBDA * penalty

    total_reward = r_eco - total_penalty

    fig_reward = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=total_reward,
        title={
            'text': f"Step Reward (r_t)<br><span style='font-size:0.8em;color:gray'>Eco: ${r_eco:.3f} | Penalty: -{total_penalty:.3f}</span>"},
        gauge={'axis': {'range': [-2, 0.5]},
               'bar': {'color': "green" if total_reward > -0.05 else "red"},
               'steps': [{'range': [-2, -0.5], 'color': "lightcoral"},
                         {'range': [-0.5, 0.5], 'color': "lightgreen"}]}
    ))

    return fig_policy, fig_power, fig_reward


if __name__ == '__main__':
    app.run(debug=True)