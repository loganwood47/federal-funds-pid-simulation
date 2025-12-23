"""Visualization functions for economic data and PID control results."""

import matplotlib.pyplot as plt
import pandas as pd
import os
from typing import Optional


def plot_raw_data(
    df: pd.DataFrame,
    save_path: Optional[str] = None,
    figsize: tuple = (12, 6),
    show: bool = True
) -> None:
    """
    Plot raw economic data: Federal Funds Rate, Inflation, and Unemployment.
    
    Args:
        df: DataFrame with 'observation_date', 'DFF', 'INF', 'UNRATE' columns
        save_path: Path to save the plot (optional)
        figsize: Figure size tuple (width, height)
        show: Whether to display the plot
    """
    plt.figure(figsize=figsize)
    plt.plot(df['observation_date'], df['DFF'], label='Federal Funds Rate')
    plt.plot(df['observation_date'], df['INF'], label='Inflation')
    plt.plot(df['observation_date'], df['UNRATE'], label='Unemployment')
    
    plt.xlabel('Observation Date')
    plt.ylabel('Value (%)')
    plt.title('Economic Indicators Over Time')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_pid_comparison(
    df: pd.DataFrame,
    save_path: Optional[str] = None,
    figsize: tuple = (12, 6),
    show: bool = True,
    alpha_hist: float = 0.4
) -> None:
    """
    Plot PID control outputs compared to historical federal funds rate.
    
    Args:
        df: DataFrame with 'observation_date', 'DFF', 'INF', 'UNRATE', 
            'infPidControl', 'unempPidControl', 'dualPidControl' columns
        save_path: Path to save the plot (optional)
        figsize: Figure size tuple (width, height)
        show: Whether to display the plot
        alpha_hist: Transparency for historical data lines
    """
    plt.figure(figsize=figsize)
    plt.plot(df['observation_date'], df['DFF'], label='Federal Funds Rate (Actual)', 
             alpha=0.75, color='g', linewidth=2)
    plt.plot(df['observation_date'], df['INF'], label='Inflation', 
             alpha=alpha_hist, color='orange')
    plt.plot(df['observation_date'], df['UNRATE'], label='Unemployment', 
             color='purple', alpha=alpha_hist)
    plt.axhline(y=2, color='orange', linestyle='--', label='Target Inflation', 
                alpha=alpha_hist)
    plt.axhline(y=4, color='purple', linestyle='--', label='Target Unemployment', 
                alpha=alpha_hist)
    
    if 'dualPidControl' in df.columns:
        plt.plot(df['observation_date'], df['dualPidControl'], 
                label='Dual PID Rate (Simulated)', color='r', linewidth=2)
    elif 'infPidControl' in df.columns:
        plt.plot(df['observation_date'], df['infPidControl'], 
                label='Inflation PID Rate (Simulated)', color='r', linewidth=2)
    
    plt.xlabel('Observation Date')
    plt.ylabel('Value (%)')
    plt.title('PID Control Simulation vs Actual Federal Funds Rate')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_optimized_control(
    df: pd.DataFrame,
    save_path: Optional[str] = None,
    figsize: tuple = (12, 6),
    show: bool = True,
    alpha_hist: float = 0.4
) -> None:
    """
    Plot optimized dual PID control output vs actual federal funds rate.
    
    Args:
        df: DataFrame with 'observation_date', 'DFF', 'INF', 'UNRATE', 'control_variable' columns
        save_path: Path to save the plot (optional)
        figsize: Figure size tuple (width, height)
        show: Whether to display the plot
        alpha_hist: Transparency for historical data lines
    """
    plt.figure(figsize=figsize)
    plt.plot(df['observation_date'], df['DFF'], label='Federal Funds Rate (Actual)', 
             color='g', linewidth=2, alpha=0.75)
    plt.plot(df['observation_date'], df['INF'], label='Inflation', 
             alpha=alpha_hist, color='orange')
    plt.plot(df['observation_date'], df['UNRATE'], label='Unemployment', 
             color='purple', alpha=alpha_hist)
    plt.plot(df['observation_date'], df['control_variable'], 
             label='Optimized Dual PID Rate (Simulated)', color='r', linewidth=2)
    plt.axhline(y=2, color='orange', linestyle='--', label='Target Inflation', 
                alpha=alpha_hist)
    plt.axhline(y=4, color='purple', linestyle='--', label='Target Unemployment', 
                alpha=alpha_hist)
    
    plt.xlabel('Observation Date')
    plt.ylabel('Value (%)')
    plt.title('Optimized Dual PID Control vs Actual Federal Funds Rate')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_inflation_pid(
    df: pd.DataFrame,
    save_path: Optional[str] = None,
    figsize: tuple = (12, 6),
    show: bool = True
) -> None:
    """
    Plot inflation PID control with target line.
    
    Args:
        df: DataFrame with 'observation_date', 'DFF', 'INF', 'infPidControl' columns
        save_path: Path to save the plot (optional)
        figsize: Figure size tuple (width, height)
        show: Whether to display the plot
    """
    plt.figure(figsize=figsize)
    plt.plot(df['observation_date'], df['DFF'], label='Federal Funds Rate')
    plt.plot(df['observation_date'], df['INF'], label='Inflation')
    plt.axhline(y=2, color='r', linestyle='--', label='Target Inflation')
    
    if 'infPidControl' in df.columns:
        plt.plot(df['observation_date'], df['infPidControl'], 
                label='Inflation PID Rate')
    
    plt.xlabel('Observation Date')
    plt.ylabel('Value (%)')
    plt.title('Inflation PID Control')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()

