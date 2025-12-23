"""PID controller implementation for dual-input control system."""

import numpy as np
import pandas as pd
from collections import deque
from typing import Tuple


def compute_pid(
    df: pd.DataFrame,
    Kp: float,
    Ki: float,
    Kd: float,
    window_size: int,
    metric: str,
    setpoint: float
) -> list[float]:
    """
    Compute PID control output for a given metric.
    
    Args:
        df: DataFrame containing the metric column
        Kp: Proportional gain
        Ki: Integral gain
        Kd: Derivative gain
        window_size: Size of the integral error window
        metric: Name of the column to use as process variable
        setpoint: Target value for the process variable
    
    Returns:
        List of control outputs
    """
    error_window = deque(maxlen=window_size)
    previous_error = 0
    control_outputs = []
    
    for val in df[metric]:
        error = val - setpoint
        
        error_window.append(error)
        integral = sum(error_window)
        derivative = error - previous_error
        
        control_output = Kp * error + Ki * integral + Kd * derivative
        
        control_outputs.append(control_output)
        previous_error = error
    
    return control_outputs


def pid_simple_compute(
    error: float,
    previous_error: float,
    integral_window: deque,
    Kp: float,
    Ki: float,
    Kd: float
) -> Tuple[float, float]:
    """
    Compute PID control output for a single time step.
    
    Args:
        error: Current error (process_variable - setpoint)
        previous_error: Previous time step error
        integral_window: Deque containing error history for integral term
        Kp: Proportional gain
        Ki: Integral gain
        Kd: Derivative gain
    
    Returns:
        Tuple of (control_output, current_error) where current_error is the same as input error
    """
    integral_window.append(error)
    integral = sum(integral_window)
    derivative = error - previous_error
    control_output = Kp * error + Ki * integral + Kd * derivative
    return control_output, error


def simulate_dual_pid(
    df: pd.DataFrame,
    gains_inf: Tuple[float, float, float],
    gains_unrate: Tuple[float, float, float],
    weights: Tuple[float, float],
    window_size: int,
    setpoint_inf: float = 2.0,
    setpoint_unrate: float = 4.0
) -> list[float]:
    """
    Simulate dual-input PID controller for inflation and unemployment.
    
    Args:
        df: DataFrame with 'INF' and 'UNRATE' columns
        gains_inf: Tuple of (Kp, Ki, Kd) for inflation PID
        gains_unrate: Tuple of (Kp, Ki, Kd) for unemployment PID
        weights: Tuple of (weight_inf, weight_unrate) for combining outputs
        window_size: Size of the integral error window
        setpoint_inf: Target inflation rate (default 2.0)
        setpoint_unrate: Target unemployment rate (default 4.0)
    
    Returns:
        List of combined control outputs
    """
    Kp_INF, Ki_INF, Kd_INF = gains_inf
    Kp_UNRATE, Ki_UNRATE, Kd_UNRATE = gains_unrate
    w_INF, w_UNRATE = weights
    
    integral_INF = deque(maxlen=window_size)
    integral_UNRATE = deque(maxlen=window_size)
    previous_error_INF = 0
    previous_error_UNRATE = 0
    
    control_outputs = []
    
    for inf, unrate in zip(df['INF'], df['UNRATE']):
        # Compute errors
        error_INF = inf - setpoint_inf
        error_UNRATE = unrate - setpoint_unrate
        
        # Compute PID outputs using pid_simple_compute (fixed bug from original)
        pid_INF, previous_error_INF = pid_simple_compute(
            error_INF, previous_error_INF, integral_INF, Kp_INF, Ki_INF, Kd_INF
        )
        pid_UNRATE, previous_error_UNRATE = pid_simple_compute(
            error_UNRATE, previous_error_UNRATE, integral_UNRATE, Kp_UNRATE, Ki_UNRATE, Kd_UNRATE
        )
        
        # Combine control outputs based on weighted error
        combined_control = (w_INF * pid_INF) + (w_UNRATE * pid_UNRATE)
        control_outputs.append(combined_control)
    
    return control_outputs

