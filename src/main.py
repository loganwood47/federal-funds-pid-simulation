"""Main script to run the Federal Funds Rate PID Controller simulation."""

import argparse
import sys
import os
import yaml
import pandas as pd

# Add src directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_fetcher import fetch_all_economic_data
from data_processor import process_fred_data, merge_economic_data
from pid_controller import compute_pid, simulate_dual_pid
from pid_tuner import tune_pid, tune_dual_pid
from visualizer import (
    plot_raw_data,
    plot_pid_comparison,
    plot_optimized_control,
    plot_inflation_pid
)


def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description="Federal Funds Rate PID Controller Simulation"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--skip-tuning",
        action="store_true",
        help="Skip PID parameter tuning and use initial values"
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Don't display plots (only save to files)"
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save plots to files"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    try:
        config = load_config(args.config)
    except FileNotFoundError:
        print(f"Error: Configuration file not found at {args.config}")
        sys.exit(1)
    except Exception as e:
        print(f"Error loading configuration: {e}")
        sys.exit(1)
    
    # Get visualization settings
    viz_config = config.get("visualization", {})
    show_plots = viz_config.get("show_plots", True) and not args.no_plots
    save_plots = viz_config.get("save_plots", True) and not args.no_save
    output_dir = viz_config.get("output_dir", "outputs")
    
    # Fetch data from FRED API
    print("Fetching economic data from FRED API...")
    try:
        fred_config = config.get("fred", {})
        data_dict = fetch_all_economic_data(
            cache_dir=fred_config.get("cache_dir", "data"),
            use_cache=fred_config.get("use_cache", True)
        )
    except Exception as e:
        print(f"Error fetching data from FRED API: {e}")
        sys.exit(1)
    
    # Process data
    print("Processing economic data...")
    processed_data = process_fred_data(data_dict)
    
    # Merge data
    df_merged = merge_economic_data(
        processed_data["unemployment"],
        processed_data["inflation"],
        processed_data["federal_funds"]
    )
    
    print(f"Data merged successfully. Shape: {df_merged.shape}")
    print(f"Date range: {df_merged['observation_date'].min()} to {df_merged['observation_date'].max()}")
    
    # Plot raw data
    if save_plots or show_plots:
        plot_raw_data(
            df_merged,
            save_path=os.path.join(output_dir, "raw_data.png") if save_plots else None,
            show=show_plots
        )
    
    # Get PID configuration
    pid_config = config.get("pid", {})
    window_size = pid_config.get("window_size", 120)
    setpoint_inf = pid_config.get("setpoint_inflation", 2.0)
    setpoint_unrate = pid_config.get("setpoint_unemployment", 4.0)
    
    if not args.skip_tuning:
        print("Tuning PID parameters...")
        
        # Tune inflation PID
        print("Tuning inflation PID...")
        initial_guess_inf = pid_config.get("initial_gains_inflation", [2.5, 0.002, 0.05])
        optimal_gains_inf = tune_pid(
            df_merged,
            initial_guess_inf,
            window_size,
            "INF",
            setpoint_inf
        )
        Kp_opt_inf, Ki_opt_inf, Kd_opt_inf = optimal_gains_inf
        print(f"Optimal Gains (Inflation): Kp={Kp_opt_inf:.3f}, Ki={Ki_opt_inf:.3f}, Kd={Kd_opt_inf:.3f}")
        
        # Tune unemployment PID
        print("Tuning unemployment PID...")
        initial_guess_unemp = pid_config.get("initial_gains_unemployment", [1.5, 0.002, 0.05])
        optimal_gains_unemp = tune_pid(
            df_merged,
            initial_guess_unemp,
            window_size,
            "UNRATE",
            setpoint_unrate
        )
        Kp_opt_unemp, Ki_opt_unemp, Kd_opt_unemp = optimal_gains_unemp
        print(f"Optimal Gains (Unemployment): Kp={Kp_opt_unemp:.3f}, Ki={Ki_opt_unemp:.3f}, Kd={Kd_opt_unemp:.3f}")
        
        # Use optimal gains
        gains_inf = (Kp_opt_inf, Ki_opt_inf, Kd_opt_inf)
        gains_unemp = (Kp_opt_unemp, Ki_opt_unemp, Kd_opt_unemp)
    else:
        print("Using initial PID parameters (skipping tuning)...")
        initial_gains_inf = pid_config.get("initial_gains_inflation", [2.5, 0.002, 0.05])
        initial_gains_unemp = pid_config.get("initial_gains_unemployment", [1.5, 0.002, 0.05])
        gains_inf = tuple(initial_gains_inf)
        gains_unemp = tuple(initial_gains_unemp)
    
    # Compute individual PID controls
    print("Computing PID control outputs...")
    df_merged['infPidControl'] = compute_pid(
        df_merged, gains_inf[0], gains_inf[1], gains_inf[2],
        window_size, 'INF', setpoint_inf
    )
    df_merged['unempPidControl'] = compute_pid(
        df_merged, gains_unemp[0], gains_unemp[1], gains_unemp[2],
        window_size, 'UNRATE', setpoint_unrate
    )
    
    # Get weights
    initial_weights = pid_config.get("initial_weights", [0.75, 0.25])
    weights = tuple(initial_weights)
    
    # Compute dual PID control
    df_merged['dualPidControl'] = (
        df_merged['infPidControl'] * weights[0] +
        df_merged['unempPidControl'] * weights[1]
    )
    
    # Plot PID comparison
    if save_plots or show_plots:
        plot_pid_comparison(
            df_merged,
            save_path=os.path.join(output_dir, "pid_comparison.png") if save_plots else None,
            show=show_plots,
            alpha_hist=viz_config.get("alpha_hist", 0.4)
        )
    
    # Tune dual PID (optional - can be time-consuming)
    print("\nTuning dual PID controller...")
    initial_guess_dual = pid_config.get("initial_guess_dual", 
                                         [0.749, 0.01, 1.374, 0.5, 0.372, 0.014, 0.407, 0.5])
    
    # Get advanced tuning options
    tuning_config = pid_config.get("tuning", {})
    time_weighted = tuning_config.get("time_weighted", False)
    recent_weight_factor = tuning_config.get("recent_weight_factor", 2.0)
    min_inf_weight = tuning_config.get("min_inf_weight", 0.0)
    two_stage = tuning_config.get("two_stage", False)
    
    if time_weighted:
        print(f"  Using time-weighted loss (recent_weight_factor={recent_weight_factor})")
    if min_inf_weight > 0:
        print(f"  Constraining inflation weight to be >= {min_inf_weight}")
    if two_stage:
        print("  Using two-stage optimization (gains first, then weights)")
    
    if not args.skip_tuning:
        optimal_params = tune_dual_pid(
            df_merged,
            initial_guess_dual,
            window_size,
            setpoint_inf,
            setpoint_unrate,
            time_weighted=time_weighted,
            recent_weight_factor=recent_weight_factor,
            min_inf_weight=min_inf_weight,
            two_stage=two_stage
        )
        
        optimal_gains_INF = optimal_params[:3]
        optimal_gains_UNRATE = optimal_params[3:6]
        optimal_weights = optimal_params[6:8]
        
        # Normalize weights
        w_sum = optimal_weights[0] + optimal_weights[1]
        optimal_weights = (optimal_weights[0] / w_sum, optimal_weights[1] / w_sum)
        
        print(f"Optimal Gains for INF: Kp={optimal_gains_INF[0]:.3f}, Ki={optimal_gains_INF[1]:.3f}, Kd={optimal_gains_INF[2]:.3f}")
        print(f"Optimal Gains for UNRATE: Kp={optimal_gains_UNRATE[0]:.3f}, Ki={optimal_gains_UNRATE[1]:.3f}, Kd={optimal_gains_UNRATE[2]:.3f}")
        print(f"Optimal Weights: INF={optimal_weights[0]:.3f}, UNRATE={optimal_weights[1]:.3f}")
        
        # Simulate with optimal parameters
        df_merged['control_variable'] = simulate_dual_pid(
            df_merged,
            optimal_gains_INF,
            optimal_gains_UNRATE,
            optimal_weights,
            window_size,
            setpoint_inf,
            setpoint_unrate
        )
    else:
        # Use initial weights
        df_merged['control_variable'] = simulate_dual_pid(
            df_merged,
            gains_inf,
            gains_unemp,
            weights,
            window_size,
            setpoint_inf,
            setpoint_unrate
        )
    
    # Plot optimized control
    if save_plots or show_plots:
        plot_optimized_control(
            df_merged,
            save_path=os.path.join(output_dir, "optimized_control.png") if save_plots else None,
            show=show_plots,
            alpha_hist=viz_config.get("alpha_hist", 0.4)
        )
    
    # Save processed data
    output_data_dir = config.get("output", {}).get("data_dir", "data")
    os.makedirs(output_data_dir, exist_ok=True)
    output_csv = os.path.join(output_data_dir, "processed_data.csv")
    df_merged.to_csv(output_csv, index=False)
    print(f"\nProcessed data saved to {output_csv}")
    
    print("\nSimulation complete!")


if __name__ == "__main__":
    main()

