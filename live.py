import dash
from dash import dcc, html
from dash.dependencies import Input, Output, State
import plotly.graph_objects as go
import numpy as np
from scipy.stats import norm

# Initialize the Dash app
app = dash.Dash(__name__)
app.title = "Live PPO-rp Agent Simulation"

# System Constants
P_MAX = 2.5  # Max ESS Power in kW
BATTERY_CAPACITY = 5.0  # Total capacity in kWh
DT = 0.25  # 15 minute time step (in hours)
PENALTY_LAMBDA = 100  # Multiplier for boundary violations


# --- MOCK ACTOR NETWORK ---
# This simulates a fully trained neural network's decision-making process.
def mock_actor_network(soc, p_pv, p_uac, omega_draw, omega_feed):
    # 1. The AI calculates the net grid load (assuming no battery)
    net_load = p_uac - p_pv

    # 2. The AI decides the "ideal" action to perfectly balance the grid to zero
    # If net_load is positive (we need power), ideal action is negative (discharge)
    # If net_load is negative (excess solar), ideal action is positive (charge)
    ideal_mu = -net_load / P_MAX

    # 3. The AI applies what it "learned" about the safety boundaries (PPO-rp logic)
    if soc > 0.8 and ideal_mu > 0:
        ideal_mu *= 0.1  # Strongly avoid charging if battery is almost full
    if soc < 0.2 and ideal_mu < 0:
        ideal_mu *= 0.1  # Strongly avoid discharging if battery is almost empty

    mu = np.clip(ideal_mu, -1.0, 1.0)

    # 4. The AI outputs its uncertainty (sigma)
    # Confident near the edges, slightly uncertain in the middle to allow exploration
    sigma = 0.02 + 0.15 * (0.5 - abs(soc - 0.5)) * 2
    sigma = np.clip(sigma, 0.01, 0.5)

    return float(mu), float(sigma)


# --- APP LAYOUT ---
app.layout = html.Div(style={'fontFamily': 'Arial, sans-serif', 'padding': '20px', 'backgroundColor': '#f4f6f9'},
                      children=[
                          html.H1("Live Deep Reinforcement Learning (PPO-rp) Microgrid Simulation",
                                  style={'color': '#2c3e50'}),
                          html.P(
                              "Watch the PPO agent read the environment, construct its policy distribution, sample continuous actions, and dynamically update the battery state in a continuous loop.",
                              style={'fontSize': '16px'}),

                          # Live Loop Component (Fires every 1500 milliseconds)
                          dcc.Interval(id='simulation-loop', interval=1500, n_intervals=0, disabled=False),

                          html.Div(style={'display': 'flex', 'gap': '20px'}, children=[

                              # LEFT COLUMN: Live Environment Controls & Actor Output
                              html.Div(style={'width': '30%', 'padding': '20px', 'backgroundColor': 'white',
                                              'borderRadius': '10px', 'boxShadow': '0 4px 8px rgba(0,0,0,0.1)'},
                                       children=[

                                           html.Div(style={'display': 'flex', 'justifyContent': 'space-between',
                                                           'alignItems': 'center'}, children=[
                                               html.H3("1. Live Environment State (s_t)", style={'color': '#2980b9'}),
                                               html.Button('Pause / Play Simulation', id='play-pause-btn', n_clicks=0,
                                                           style={'backgroundColor': '#27ae60', 'color': 'white',
                                                                  'border': 'none', 'padding': '10px 15px',
                                                                  'borderRadius': '5px', 'cursor': 'pointer'})
                                           ]),

                                           html.Label("Battery SoC (Auto-updates via AI action):",
                                                      style={'fontWeight': 'bold', 'marginTop': '15px',
                                                             'display': 'block'}),
                                           dcc.Slider(id='soc', min=0.0, max=1.0, step=0.01, value=0.5,
                                                      marks={0.1: '10% (Min)', 0.9: '90% (Max)'}),

                                           html.Label("PV Generation (kW) [Change Live]:",
                                                      style={'fontWeight': 'bold', 'marginTop': '15px',
                                                             'display': 'block'}),
                                           dcc.Slider(id='p_pv', min=0.0, max=5.0, step=0.1, value=3.0,
                                                      marks={0: '0 kW', 5: '5 kW'}),

                                           html.Label("Household Load (UAC) (kW) [Change Live]:",
                                                      style={'fontWeight': 'bold', 'marginTop': '15px',
                                                             'display': 'block'}),
                                           dcc.Slider(id='p_uac', min=0.0, max=5.0, step=0.1, value=1.0,
                                                      marks={0: '0 kW', 5: '5 kW'}),

                                           html.Label("Grid Draw Price ($/kWh):",
                                                      style={'fontWeight': 'bold', 'marginTop': '15px',
                                                             'display': 'block'}),
                                           dcc.Slider(id='omega_draw', min=0.05, max=0.50, step=0.01, value=0.20,
                                                      marks={0.2: '$0.20', 0.5: '$0.50'}),

                                           html.Label("Grid Feed Revenue ($/kWh):",
                                                      style={'fontWeight': 'bold', 'marginTop': '15px',
                                                             'display': 'block'}),
                                           dcc.Slider(id='omega_feed', min=0.01, max=0.20, step=0.01, value=0.08,
                                                      marks={0.01: '$0.01', 0.20: '$0.20'}),

                                           html.Hr(),

                                           # Automated Actor Output Display
                                           html.H3("2. Automated Actor Network Output", style={'color': '#8e44ad'}),
                                           html.P(
                                               "The neural network reads the sliders above and instantly outputs the Gaussian parameters:",
                                               style={'fontSize': '13px'}),
                                           html.Div(id='actor-output-text',
                                                    style={'backgroundColor': '#f8f9fa', 'padding': '15px',
                                                           'borderRadius': '8px', 'fontFamily': 'monospace',
                                                           'fontSize': '16px', 'fontWeight': 'bold',
                                                           'color': '#2c3e50'})
                                       ]),

                              # RIGHT COLUMN: Visualizations
                              html.Div(
                                  style={'width': '70%', 'display': 'flex', 'flexDirection': 'column', 'gap': '20px'},
                                  children=[
                                      # Row 1: The Dynamic Policy Distribution
                                      html.Div(
                                          style={'backgroundColor': 'white', 'padding': '15px', 'borderRadius': '10px',
                                                 'boxShadow': '0 4px 8px rgba(0,0,0,0.1)'}, children=[
                                              dcc.Graph(id='policy-graph')
                                          ]),

                                      # Row 2: Physical Power Balance and Reward
                                      html.Div(style={'display': 'flex', 'gap': '20px'}, children=[
                                          html.Div(style={'width': '50%', 'backgroundColor': 'white', 'padding': '15px',
                                                          'borderRadius': '10px',
                                                          'boxShadow': '0 4px 8px rgba(0,0,0,0.1)'}, children=[
                                              dcc.Graph(id='power-bar')
                                          ]),
                                          html.Div(style={'width': '50%', 'backgroundColor': 'white', 'padding': '15px',
                                                          'borderRadius': '10px',
                                                          'boxShadow': '0 4px 8px rgba(0,0,0,0.1)'}, children=[
                                              dcc.Graph(id='reward-indicator')
                                          ])
                                      ])
                                  ])
                          ])
                      ])


# --- CALLBACK 1: Play/Pause Button Logic ---
@app.callback(
    Output('simulation-loop', 'disabled'),
    Input('play-pause-btn', 'n_clicks'),
    State('simulation-loop', 'disabled')
)
def toggle_simulation(n_clicks, is_disabled):
    if n_clicks > 0:
        return not is_disabled
    return is_disabled


# --- CALLBACK 2: The Core Simulation Engine ---
@app.callback(
    [Output('policy-graph', 'figure'),
     Output('power-bar', 'figure'),
     Output('reward-indicator', 'figure'),
     Output('actor-output-text', 'children'),
     Output('soc', 'value')],  # Auto-updates the SoC slider to create a closed loop
    [Input('simulation-loop', 'n_intervals'),
     Input('p_pv', 'value'),
     Input('p_uac', 'value'),
     Input('omega_draw', 'value'),
     Input('omega_feed', 'value')],
    [State('soc', 'value')]
)
def run_simulation_step(n_intervals, p_pv, p_uac, omega_draw, omega_feed, current_soc):
    # 1. Forward Pass: Actor Network calculates μ and σ
    mu, sigma = mock_actor_network(current_soc, p_pv, p_uac, omega_draw, omega_feed)

    # 2. Construct the Gaussian Curve
    x_axis = np.linspace(-1.5, 1.5, 500)
    y_axis = norm.pdf(x_axis, mu, sigma)

    # 3. Sample the Action (Stochasticity via normal distribution)
    sampled_a = np.random.normal(mu, sigma)
    sampled_a_clipped = np.clip(sampled_a, -1.0, 1.0)  # Physical hardware limits

    # Update Actor Text Box
    actor_text = [
        html.Span(f"Mean (μ): {mu:+.3f} (Ideal Center)", style={'display': 'block'}),
        html.Span(f"Std Dev (σ): {sigma:.3f} (Uncertainty Spread)", style={'display': 'block'}),
        html.Hr(style={'margin': '10px 0'}),
        html.Span(f"Sampled Action (a_t): {sampled_a_clipped:+.3f}", style={'color': '#c0392b'})
    ]

    # Build Policy Graph
    fig_policy = go.Figure()
    fig_policy.add_trace(go.Scatter(x=x_axis, y=y_axis, mode='lines', name='Probability Density π(a|s)',
                                    line=dict(color='#8e44ad', width=3)))
    fig_policy.add_trace(
        go.Scatter(x=[sampled_a_clipped, sampled_a_clipped], y=[0, norm.pdf(sampled_a_clipped, mu, sigma)],
                   mode='lines+markers', name=f'Action Fired: {sampled_a_clipped:.3f}',
                   line=dict(color='#e74c3c', width=3, dash='dash'), marker=dict(size=12, symbol='diamond')))

    fig_policy.update_layout(title="Continuous Policy Distribution π(a|s) & Action Sampling",
                             xaxis_title="Action Space [-1.0 (Discharge) to 1.0 (Charge)]",
                             yaxis_title="Probability Density",
                             shapes=[dict(type="rect", x0=-1, x1=1, y0=0, y1=max(y_axis) * 1.1, fillcolor="#2ecc71",
                                          opacity=0.1, layer="below", line_width=0)],
                             margin=dict(l=40, r=40, t=40, b=40))

    # 4. Physical Translation & Grid Physics
    p_ess = sampled_a_clipped * P_MAX
    p_g = p_uac - p_pv + p_ess  # Grid Connection Point Balance

    power_colors = ['#f1c40f', '#e67e22', '#3498db', '#95a5a6']
    power_values = [p_pv, p_uac, p_ess, p_g]
    power_labels = ['PV Gen (+)', 'UAC Load (-)', 'ESS Setpoint', 'Grid Balance (P_G)']

    fig_power = go.Figure(data=[go.Bar(x=power_labels, y=power_values, marker_color=power_colors,
                                       text=[f"{val:+.2f} kW" for val in power_values], textposition='auto')])
    fig_power.update_layout(title="Real-Time GCP Balancing (kW)", yaxis_title="Power (kW)",
                            margin=dict(l=40, r=40, t=40, b=40))

    # 5. Reward Calculation (PPO-rp Logic)
    p_g_draw = max(0, p_g)
    p_g_feed = abs(min(0, p_g))
    r_eco = (omega_feed * p_g_feed) - (omega_draw * p_g_draw)

    # 6. Environmental Feedback (Auto-update SoC)
    energy_change_kwh = p_ess * DT
    next_soc = current_soc + (energy_change_kwh / BATTERY_CAPACITY)

    # Safety Boundary Penalty
    penalty = max(0, 0.1 - next_soc) + max(0, next_soc - 0.9)
    total_penalty = PENALTY_LAMBDA * penalty
    total_reward = r_eco - total_penalty

    # Clip SoC so the slider doesn't crash if it goes completely out of bounds
    next_soc_clipped = np.clip(next_soc, 0.0, 1.0)

    fig_reward = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=total_reward,
        title={
            'text': f"Instantaneous Reward (r_t)<br><span style='font-size:0.8em;color:gray'>Economic: ${r_eco:.3f} | Penalty: -{total_penalty:.3f}</span>"},
        gauge={'axis': {'range': [-2, 0.5]},
               'bar': {'color': "#27ae60" if total_reward > -0.05 else "#e74c3c"},
               'steps': [{'range': [-2, -0.5], 'color': "#fadbd8"},
                         {'range': [-0.5, 0.5], 'color': "#d5f5e3"}]}
    ))
    fig_reward.update_layout(margin=dict(l=40, r=40, t=60, b=40))

    return fig_policy, fig_power, fig_reward, actor_text, next_soc_clipped


if __name__ == '__main__':
    app.run(debug=True)