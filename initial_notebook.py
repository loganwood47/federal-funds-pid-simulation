import matplotlib.pyplot as plt
import numpy as np
import math
import pandas as pd
from collections import deque
from scipy.optimize import minimize

empDf = pd.read_csv('UNRATE.csv')
ffRateDf = pd.read_csv('DFF.csv')
infDf = pd.read_csv('STICKYCORECPI.csv')

empDf['observation_date'] = pd.to_datetime(empDf['observation_date'])
infDf['observation_date'] = pd.to_datetime(infDf['observation_date'])
ffRateDf['observation_date'] = pd.to_datetime(ffRateDf['observation_date'])

monthlyFfDf = ffRateDf.groupby(ffRateDf['observation_date'].dt.to_period("M"))["DFF"].mean().reset_index()

monthlyFfDf['observation_date'] = monthlyFfDf['observation_date'].dt.to_timestamp()

# monthlyFfDf.head()

dfMerged = monthlyFfDf.merge(infDf, on='observation_date', how='inner').merge(empDf, on='observation_date', how='inner').rename(columns={'CORESTICKM159SFRBATL':'INF'})

dfMerged.head()

plt.plot(dfMerged['observation_date'], dfMerged['DFF'], label='Federal Funds Rate')
plt.plot(dfMerged['observation_date'], dfMerged['INF'], label='Inflation')
plt.plot(dfMerged['observation_date'], dfMerged['UNRATE'], label='Unemployment')

plt.legend()
plt.show()

# Taylor Rule addition

dfMerged['Taylor'] = 3 + 1.5*(dfMerged['INF'] - 2) + 0.5*(4 - dfMerged['UNRATE'])

plt.plot(dfMerged['observation_date'], dfMerged['DFF'], label='Federal Funds Rate')
plt.plot(dfMerged['observation_date'], dfMerged['INF'], label='Inflation')
plt.plot(dfMerged['observation_date'], dfMerged['UNRATE'], label='Unemployment')

plt.plot(dfMerged['observation_date'], dfMerged['Taylor'], label='Taylor Rule Rate')

plt.legend()
plt.show()

KpI, KiI, KdI = 1.5, 0.002, 0.05

KpU, KiU, KdU = 0.5, 0.1, 0.05

integralInf = 0
previousErrorInf = 0

integralUn = 0
previousErrorUn = 0

def computePid(df, Kp, Ki, Kd, windowSize, metric, setpoint):
  errorWindow = deque(maxlen=windowSize)
  previousError = 0
  controlOutputs = []

  for val in df[metric]:
    error = val - setpoint

    errorWindow.append(error)
    integral = sum(errorWindow)
    derivative = error - previousError

    controlOutput = Kp*error + Ki*integral + Kd*derivative

    controlOutputs.append(controlOutput)

    previousError = error

  return(controlOutputs)

plt.plot(dfMerged['observation_date'], dfMerged['DFF'], label='Federal Funds Rate')
plt.plot(dfMerged['observation_date'], dfMerged['INF'], label='Inflation')
# plt.plot(dfMerged['observation_date'], dfMerged['UNRATE'], label='Unemployment')
plt.axhline(y=2, color='r', linestyle='--', label='Target Inflation')

# plt.plot(dfMerged['observation_date'], dfMerged['Taylor'], label='Taylor Rule Rate')


dfMerged['infPidControl'] = computePid(dfMerged, 2.5, 0.002, 0.05, 120, 'INF', 2)
dfMerged['unempPidControl'] = computePid(dfMerged, 1.5, 0.002, 0.05, 120, 'UNRATE', 4)
plt.plot(dfMerged['observation_date'], dfMerged['infPidControl'], label='Inflation PID Rate')

plt.legend()
plt.show()


def pidLoss(params, df, window_size, metric, setpoint):
    Kp, Ki, Kd = params
    pid_output = computePid(df, Kp, Ki, Kd, window_size, metric, setpoint)
    # Calculate the error between PID output and historical FF values
    error = np.array(pid_output) - df['DFF'].values
    return np.mean(error**2)  # Mean Squared Error (MSE)

def tunePid(df, initial_guess, window_size, metric, setpoint):
    result = minimize(
        pidLoss,
        initial_guess,
        args=(df, window_size, metric, setpoint),
        bounds=[(0, 10), (0, 10), (0, 10)],  # Set reasonable bounds for gains
        method='L-BFGS-B'
    )
    return result.x

# tune inflation pid

initialGuess = [2.5, 0.002, 0.05]
optimalGainsInf = tunePid(dfMerged, initialGuess, window_size=120, metric='INF', setpoint=2)

Kp_opt_inf, Ki_opt_inf, Kd_opt_inf = optimalGainsInf
print(f"Optimal Gains (Inflation):\nKp = {Kp_opt_inf:.3f}, Ki = {Ki_opt_inf:.3f}, Kd = {Kd_opt_inf:.3f}")

optimalGainsUnemp = tunePid(dfMerged, initialGuess, window_size=120, metric='UNRATE', setpoint=4)

Kp_opt_unemp, Ki_opt_unemp, Kd_opt_unemp = optimalGainsUnemp
print(f"Optimal Gains (Unemployment):\nKp = {Kp_opt_unemp:.3f}, Ki = {Ki_opt_unemp:.3f}, Kd = {Kd_opt_unemp:.3f}")

alphaHist = 0.4

plt.figure(figsize=(12, 6))
plt.plot(dfMerged['observation_date'], dfMerged['DFF'], label='Federal Funds Rate', alpha=0.75, color='g')
plt.plot(dfMerged['observation_date'], dfMerged['INF'], label='Inflation', alpha=alphaHist, color='orange')
plt.plot(dfMerged['observation_date'], dfMerged['UNRATE'], label='Unemployment', color='purple', alpha=alphaHist)
plt.axhline(y=2, color='orange', linestyle='--', label='Target Inflation', alpha=alphaHist)
plt.axhline(y=4, color='purple', linestyle='--', label='Target Unemployment', alpha=alphaHist)

plt.plot(dfMerged['observation_date'], dfMerged['Taylor'], label='Taylor Rule Rate', color='c')


dfMerged['infPidControl'] = computePid(dfMerged, Kp_opt_inf, Ki_opt_inf, Kd_opt_inf, 120, 'INF', 2)
dfMerged['unempPidControl'] = computePid(dfMerged, Kp_opt_unemp, Ki_opt_unemp, Kd_opt_unemp, 120, 'UNRATE', 4)

# dfMerged['infPidControl'] = computePid(dfMerged, 0.96, 0.7, 0.3, 120, 'INF', 2)
# dfMerged['unempPidControl'] = computePid(dfMerged, 0.2, 0.12, 0.28, 120, 'UNRATE', 4)

weights = {'inf':0.75, 'un':0.25}

dfMerged['dualPidControl'] = dfMerged['infPidControl']*weights['inf'] + dfMerged['unempPidControl']*weights['un']

# plt.plot(dfMerged['observation_date'], dfMerged['infPidControl'], label='Inflation PID Rate')
# plt.plot(dfMerged['observation_date'], dfMerged['unempPidControl'], label='Unemployment PID Rate')
plt.plot(dfMerged['observation_date'], dfMerged['dualPidControl'], label='Dual PID Rate', color='r')

plt.legend()
plt.show()

def pidSimpleCompute(error, previous_error, integral_window, Kp, Ki, Kd):
    integral_window.append(error)
    integral = sum(integral_window)
    derivative = error - previous_error
    control_output = Kp*error + Ki*integral + Kd*derivative
    return control_output, error

def simulate_dual_pid(df, gains_INF, gains_UNRATE, weights, window_size):
    Kp_INF, Ki_INF, Kd_INF = gains_INF
    Kp_UNRATE, Ki_UNRATE, Kd_UNRATE = gains_UNRATE
    w_INF, w_UNRATE = weights

    integral_INF = deque(maxlen=window_size)
    integral_UNRATE = deque(maxlen=window_size)
    previous_error_INF = 0
    previous_error_UNRATE = 0

    control_outputs = []

    for inf, unrate in zip(df['INF'], df['UNRATE']):
        # Compute errors
        error_INF = inf - 2
        error_UNRATE = unrate - 4

        # Compute PID outputs
        pid_INF, previous_error_INF = pidSimpleCompute(
            error_INF, previous_error_INF, integral_INF, Kp_INF, Ki_INF, Kd_INF
        )
        pid_UNRATE, previous_error_UNRATE = computePid(
            error_UNRATE, previous_error_UNRATE, integral_UNRATE, Kp_UNRATE, Ki_UNRATE, Kd_UNRATE
        )

        # Combine control outputs based on weighted error
        combined_control = (w_INF * pid_INF) + (w_UNRATE * pid_UNRATE)
        control_outputs.append(combined_control)

    return control_outputs



# Objective function: minimize combined error
def combined_loss(params, df, window_size):
    # Split params into gains and weights
    Kp_INF, Ki_INF, Kd_INF, Kp_UNRATE, Ki_UNRATE, Kd_UNRATE, w_INF, w_UNRATE = params

    # Normalize weights so they sum to 1
    w_sum = w_INF + w_UNRATE
    w_INF /= w_sum
    w_UNRATE /= w_sum

    # Simulate control
    control_output = simulate_dual_pid(
        df,
        (Kp_INF, Ki_INF, Kd_INF),
        (Kp_UNRATE, Ki_UNRATE, Kd_UNRATE),
        (w_INF, w_UNRATE),
        window_size
    )

    # Calculate the combined weighted error
    error_INF = df['INF'] - 2
    error_UNRATE = df['UNRATE'] - 4
    combined_error = w_INF * np.mean(error_INF**2) + w_UNRATE * np.mean(error_UNRATE**2)

    return combined_error

# Tune gains and weights
def tune_dual_pid(df, initial_guess, window_size):
    result = minimize(
        combined_loss,
        initial_guess,
        args=(df, window_size),
        bounds=[(0, 10)] * 6 + [(0, 1), (0, 1)],  # Gains and weights bounds
        method='L-BFGS-B'
    )
    return result.x

# Initial guess for PID gains and weights
# Kp = 0.749, Ki = 0.010, Kd = 1.374
# Optimal Gains (Unemployment):
# Kp = 0.372, Ki = 0.014, Kd = 0.407

initial_guess = [0.749, 0.01, 01.374, 0.5, 0.372, 0.014, 0.407, 0.5]

# Tune the controller
optimal_params = tune_dual_pid(dfMerged, initial_guess, window_size=120)

# Split out the optimal parameters
optimal_gains_INF = optimal_params[:3]
optimal_gains_UNRATE = optimal_params[3:6]
optimal_weights = [0.9, 0.1] #optimal_params[6:8]

# Print the results
print(f"Optimal Gains for INF: Kp={optimal_gains_INF[0]}, Ki={optimal_gains_INF[1]}, Kd={optimal_gains_INF[2]}")
print(f"Optimal Gains for UNRATE: Kp={optimal_gains_UNRATE[0]}, Ki={optimal_gains_UNRATE[1]}, Kd={optimal_gains_UNRATE[2]}")
print(f"Optimal Weights: INF={optimal_weights[0]}, UNRATE={optimal_weights[1]}")

# Plot the optimized control output
dfMerged['control_variable'] = simulate_dual_pid(
    dfMerged, optimal_gains_INF, optimal_gains_UNRATE, optimal_weights, window_size=120
)


plt.figure(figsize=(12, 6))
plt.plot(dfMerged['observation_date'], dfMerged['INF'], label='INF (Process Variable)')
plt.plot(dfMerged['observation_date'], dfMerged['UNRATE'], label='UNRATE (Process Variable)')
plt.plot(dfMerged['observation_date'], dfMerged['control_variable'], label='Control Variable (PID Output)')

plt.xlabel('Observation Date')
plt.ylabel('Value')
plt.title('Two-Degree-of-Freedom PID Control for INF and UNRATE')
plt.legend()
plt.grid()
plt.show()