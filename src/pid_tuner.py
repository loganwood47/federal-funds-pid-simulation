"""PID parameter tuning and optimization functions."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from typing import Tuple
from pid_controller import compute_pid, simulate_dual_pid


def pid_loss(
    params: np.ndarray,
    df: pd.DataFrame,
    window_size: int,
    metric: str,
    setpoint: float
) -> float:
    """
    Loss function for single PID tuning.
    
    Calculates mean squared error between PID output and historical federal funds rate.
    
    Args:
        params: Array of [Kp, Ki, Kd]
        df: DataFrame with metric and 'DFF' columns
        window_size: Size of the integral error window
        metric: Name of the column to use as process variable
        setpoint: Target value for the process variable
    
    Returns:
        Mean squared error
    """
    Kp, Ki, Kd = params
    pid_output = compute_pid(df, Kp, Ki, Kd, window_size, metric, setpoint)
    # Calculate the error between PID output and historical FF values
    error = np.array(pid_output) - df['DFF'].values
    return np.mean(error**2)  # Mean Squared Error (MSE)


def tune_pid(
    df: pd.DataFrame,
    initial_guess: list[float],
    window_size: int,
    metric: str,
    setpoint: float,
    bounds: Tuple[Tuple[float, float], ...] = ((0, 10), (0, 10), (0, 10))
) -> np.ndarray:
    """
    Tune PID parameters to minimize error with historical federal funds rate.
    
    Args:
        df: DataFrame with metric and 'DFF' columns
        initial_guess: Initial guess for [Kp, Ki, Kd]
        window_size: Size of the integral error window
        metric: Name of the column to use as process variable
        setpoint: Target value for the process variable
        bounds: Bounds for optimization [(Kp_min, Kp_max), (Ki_min, Ki_max), (Kd_min, Kd_max)]
    
    Returns:
        Array of optimal [Kp, Ki, Kd]
    """
    result = minimize(
        pid_loss,
        initial_guess,
        args=(df, window_size, metric, setpoint),
        bounds=bounds,
        method='L-BFGS-B'
    )
    return result.x


def combined_loss(
    params: np.ndarray,
    df: pd.DataFrame,
    window_size: int,
    setpoint_inf: float = 2.0,
    setpoint_unrate: float = 4.0,
    time_weighted: bool = False,
    recent_weight_factor: float = 2.0
) -> float:
    """
    Combined loss function for dual PID tuning.
    
    Minimizes error between PID output and historical federal funds rate.
    
    Args:
        params: Array of [Kp_INF, Ki_INF, Kd_INF, Kp_UNRATE, Ki_UNRATE, Kd_UNRATE, w_INF, w_UNRATE]
        df: DataFrame with 'INF', 'UNRATE', and 'DFF' columns
        window_size: Size of the integral error window
        setpoint_inf: Target inflation rate (default 2.0)
        setpoint_unrate: Target unemployment rate (default 4.0)
        time_weighted: If True, weight recent periods more heavily
        recent_weight_factor: Multiplier for recent periods when time_weighted=True
    
    Returns:
        Combined weighted error
    """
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
        window_size,
        setpoint_inf,
        setpoint_unrate
    )
    
    # Calculate the error between PID output and historical FF values
    error = np.array(control_output) - df['DFF'].values
    
    if time_weighted:
        # Weight recent periods more heavily (exponential decay)
        n = len(error)
        weights = np.exp(np.linspace(0, recent_weight_factor, n))
        weights = weights / weights.sum() * n  # Normalize so mean weight = 1
        combined_error = np.mean(weights * error**2)
    else:
        combined_error = np.mean(error**2)  # Mean Squared Error (MSE)
    
    return combined_error


def combined_loss_weights_only(
    params: np.ndarray,
    df: pd.DataFrame,
    gains_inf: Tuple[float, float, float],
    gains_unrate: Tuple[float, float, float],
    window_size: int,
    setpoint_inf: float = 2.0,
    setpoint_unrate: float = 4.0,
    time_weighted: bool = False,
    recent_weight_factor: float = 2.0
) -> float:
    """
    Loss function for optimizing weights only (gains are fixed).
    
    Args:
        params: Array of [w_INF, w_UNRATE]
        df: DataFrame with 'INF', 'UNRATE', and 'DFF' columns
        gains_inf: Fixed gains for inflation PID (Kp, Ki, Kd)
        gains_unrate: Fixed gains for unemployment PID (Kp, Ki, Kd)
        window_size: Size of the integral error window
        setpoint_inf: Target inflation rate (default 2.0)
        setpoint_unrate: Target unemployment rate (default 4.0)
        time_weighted: If True, weight recent periods more heavily
        recent_weight_factor: Multiplier for recent periods when time_weighted=True
    
    Returns:
        Combined weighted error
    """
    w_INF, w_UNRATE = params
    
    # Normalize weights so they sum to 1
    w_sum = w_INF + w_UNRATE
    w_INF /= w_sum
    w_UNRATE /= w_sum
    
    # Simulate control
    control_output = simulate_dual_pid(
        df,
        gains_inf,
        gains_unrate,
        (w_INF, w_UNRATE),
        window_size,
        setpoint_inf,
        setpoint_unrate
    )
    
    # Calculate the error between PID output and historical FF values
    error = np.array(control_output) - df['DFF'].values
    
    if time_weighted:
        # Weight recent periods more heavily (exponential decay)
        n = len(error)
        weights = np.exp(np.linspace(0, recent_weight_factor, n))
        weights = weights / weights.sum() * n  # Normalize so mean weight = 1
        combined_error = np.mean(weights * error**2)
    else:
        combined_error = np.mean(error**2)  # Mean Squared Error (MSE)
    
    return combined_error


def tune_dual_pid(
    df: pd.DataFrame,
    initial_guess: list[float],
    window_size: int,
    setpoint_inf: float = 2.0,
    setpoint_unrate: float = 4.0,
    bounds: Tuple[Tuple[float, float], ...] = None,
    time_weighted: bool = False,
    recent_weight_factor: float = 2.0,
    min_inf_weight: float = 0.0,
    two_stage: bool = False
) -> np.ndarray:
    """
    Tune dual PID parameters and weights to minimize combined error.
    
    Args:
        df: DataFrame with 'INF', 'UNRATE', and 'DFF' columns
        initial_guess: Initial guess for [Kp_INF, Ki_INF, Kd_INF, Kp_UNRATE, Ki_UNRATE, Kd_UNRATE, w_INF, w_UNRATE]
        window_size: Size of the integral error window
        setpoint_inf: Target inflation rate (default 2.0)
        setpoint_unrate: Target unemployment rate (default 4.0)
        bounds: Bounds for optimization (default: 6 gain bounds + 2 weight bounds)
        time_weighted: If True, weight recent periods more heavily in loss calculation
        recent_weight_factor: Multiplier for recent periods when time_weighted=True
        min_inf_weight: Minimum weight for inflation (0.0 to 1.0). Forces inflation to have at least this weight.
        two_stage: If True, optimize gains first, then optimize weights separately
    
    Returns:
        Array of optimal parameters
    """
    if bounds is None:
        # Default bounds: 6 gains (0-10) + 2 weights (0-1)
        # Adjust weight bounds based on min_inf_weight
        if min_inf_weight > 0:
            bounds = tuple([(0, 10)] * 6 + [(min_inf_weight, 1), (0, 1 - min_inf_weight)])
        else:
            bounds = tuple([(0, 10)] * 6 + [(0, 1), (0, 1)])
    
    if two_stage:
        # Stage 1: Optimize gains only (use initial weights)
        initial_gains = initial_guess[:6]
        initial_weights = initial_guess[6:8]
        
        # Normalize initial weights
        w_sum = initial_weights[0] + initial_weights[1]
        initial_weights = (initial_weights[0] / w_sum, initial_weights[1] / w_sum)
        
        # Create loss function with fixed weights
        def loss_gains_only(params):
            full_params = np.concatenate([params, initial_weights])
            return combined_loss(
                full_params, df, window_size, setpoint_inf, setpoint_unrate,
                time_weighted, recent_weight_factor
            )
        
        # Optimize gains
        gain_bounds = tuple([(0, 10)] * 6)
        result_gains = minimize(
            loss_gains_only,
            initial_gains,
            bounds=gain_bounds,
            method='L-BFGS-B'
        )
        optimal_gains = result_gains.x
        
        # Stage 2: Optimize weights only (use optimal gains)
        optimal_gains_inf = tuple(optimal_gains[:3])
        optimal_gains_unrate = tuple(optimal_gains[3:6])
        
        # Create loss function with fixed gains
        def loss_weights_only(params):
            return combined_loss_weights_only(
                params, df, optimal_gains_inf, optimal_gains_unrate,
                window_size, setpoint_inf, setpoint_unrate,
                time_weighted, recent_weight_factor
            )
        
        # Optimize weights
        if min_inf_weight > 0:
            weight_bounds = ((min_inf_weight, 1), (0, 1 - min_inf_weight))
        else:
            weight_bounds = ((0, 1), (0, 1))
        
        result_weights = minimize(
            loss_weights_only,
            initial_weights,
            bounds=weight_bounds,
            method='L-BFGS-B'
        )
        optimal_weights = result_weights.x
        
        # Combine results
        return np.concatenate([optimal_gains, optimal_weights])
    else:
        # Single-stage optimization
        result = minimize(
            combined_loss,
            initial_guess,
            args=(df, window_size, setpoint_inf, setpoint_unrate, time_weighted, recent_weight_factor),
            bounds=bounds,
            method='L-BFGS-B'
        )
        return result.x

