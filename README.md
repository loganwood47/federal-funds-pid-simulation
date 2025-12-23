# Federal Funds Rate PID Controller Simulation

This project simulates an ideal federal funds rate using a dual-input PID (Proportional-Integral-Derivative) controller in response to historical unemployment and inflation rates. The simulation fetches economic data directly from the FRED (Federal Reserve Economic Data) API and compares the PID controller output to the historical federal funds rate.

## Features

- **FRED API Integration**: Automatically fetches economic data from the Federal Reserve Economic Data API
- **Dual-Input PID Controller**: Implements separate PID controllers for inflation and unemployment, then combines them with weighted averaging
- **Parameter Tuning**: Uses optimization algorithms to tune PID parameters to match historical federal funds rates
- **Visualization**: Generates comprehensive plots comparing PID simulation outputs to actual federal funds rates

## Setup

### Prerequisites

- Python 3.8 or higher
- FRED API key (free from [FRED API](https://fred.stlouisfed.org/docs/api/api_key.html))

### Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd federal-funds-pid-simulation
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Get a FRED API key:
   - Visit [FRED API Key Registration](https://fred.stlouisfed.org/docs/api/api_key.html)
   - Sign up for a free account
   - Generate an API key

4. Configure your API key:
   - Copy `.env.example` to `.env`:
     ```bash
     cp .env.example .env
     ```
   - Edit `.env` and add your FRED API key:
     ```
     FRED_API_KEY=your_actual_api_key_here
     ```

## Usage

### Basic Usage

Run the simulation with default settings:

```bash
python src/main.py
```

This will:
1. Fetch economic data from FRED API (or use cached data if available)
2. Process and merge the data
3. Tune PID parameters to match historical federal funds rates
4. Generate visualizations and save them to the `outputs/` directory

### Command-Line Options

```bash
python src/main.py [OPTIONS]
```

Options:
- `--config PATH`: Specify a custom configuration file (default: `config/config.yaml`)
- `--skip-tuning`: Skip PID parameter tuning and use initial parameter values (faster execution)
- `--no-plots`: Don't display plots (only save to files)
- `--no-save`: Don't save plots to files (only display)

### Examples

Run without tuning (faster):
```bash
python src/main.py --skip-tuning
```

Run without displaying plots:
```bash
python src/main.py --no-plots
```

Use a custom configuration:
```bash
python src/main.py --config config/custom_config.yaml
```

## Project Structure

```
federal-funds-pid-simulation/
├── src/
│   ├── __init__.py
│   ├── data_fetcher.py      # FRED API integration
│   ├── data_processor.py    # Data cleaning and merging
│   ├── pid_controller.py    # PID controller implementation
│   ├── pid_tuner.py         # PID parameter optimization
│   ├── visualizer.py        # Plotting functions
│   └── main.py              # Main execution script
├── config/
│   └── config.yaml          # Configuration file
├── data/                    # Cached FRED data
├── outputs/                 # Generated plots and results
├── requirements.txt         # Python dependencies
├── .env.example             # Example environment variables
└── README.md                # This file
```

## Configuration

Edit `config/config.yaml` to customize:

- **PID Parameters**: Initial gains, setpoints, window sizes
- **Advanced Tuning Options**: Time-weighted loss, weight constraints, two-stage optimization
- **Visualization Settings**: Figure sizes, output directories
- **FRED API Settings**: Series IDs, caching options

### Advanced Tuning Options

If your PID output doesn't match the actual federal funds rate well, try these tuning options in `config/config.yaml`:

1. **Time-Weighted Loss** (`time_weighted: true`): Weight recent periods more heavily, as the Fed's priorities may have evolved over time.

2. **Minimum Inflation Weight** (`min_inf_weight: 0.5`): Force inflation to have at least this weight (0.0 to 1.0). If you notice inflation is under-weighted, try setting this to 0.5 or higher.

3. **Two-Stage Optimization** (`two_stage: true`): Optimize gains first, then optimize weights separately. This can help find better solutions when gains and weights interact.

4. **Recent Weight Factor** (`recent_weight_factor: 2.0`): When time-weighted, controls how much more recent periods matter (higher = more emphasis on recent data).

**Example configuration for better inflation weighting:**
```yaml
pid:
  tuning:
    time_weighted: true
    recent_weight_factor: 2.0
    min_inf_weight: 0.6  # Force inflation to be at least 60% of weight
    two_stage: true
```

## How It Works

### PID Controller

The PID controller uses three terms to calculate the control output:

1. **Proportional (P)**: Responds to current error
2. **Integral (I)**: Accumulates past errors over a window
3. **Derivative (D)**: Responds to rate of change of error

For each economic indicator (inflation and unemployment), a separate PID controller calculates a suggested federal funds rate. These are then combined using weighted averaging:

```
dual_rate = weight_inf * pid_inf + weight_unemp * pid_unemp
```

### Parameter Tuning

The optimization process uses scipy's `minimize` function with the L-BFGS-B algorithm to find PID parameters that minimize the mean squared error between the PID output and historical federal funds rates.

### Data Sources

The simulation uses three economic series from FRED:
- **UNRATE**: Unemployment Rate
- **DFF**: Federal Funds Rate (Effective)
- **CORESTICKM159SFRBATL**: Sticky Price Consumer Price Index (Inflation)

## Outputs

The simulation generates several outputs:

1. **Plots** (saved to `outputs/`):
   - `raw_data.png`: Raw economic indicators (Federal Funds Rate, Inflation, Unemployment)
   - `pid_comparison.png`: PID outputs vs actual federal funds rate
   - `optimized_control.png`: Optimized dual PID control vs actual federal funds rate

2. **Data** (saved to `data/`):
   - `processed_data.csv`: Merged and processed economic data with all calculated rates

3. **Cached Data** (saved to `data/`):
   - Cached FRED API responses to avoid repeated API calls

## Troubleshooting

### FRED API Key Issues

If you get an error about the FRED API key:
1. Make sure you've created a `.env` file with your API key
2. Verify your API key is correct at the [FRED API website](https://fred.stlouisfed.org/docs/api/api_key.html)
3. Check that the `.env` file is in the project root directory

### Data Fetching Issues

If data fetching fails:
- Check your internet connection
- Verify the FRED API is accessible
- Check that the series IDs in `config/config.yaml` are correct
- Try deleting cached data in the `data/` directory and re-running

### Import Errors

If you encounter import errors:
- Make sure all dependencies are installed: `pip install -r requirements.txt`
- Verify you're running Python 3.8 or higher: `python --version`
- Check that you're running from the project root directory

## License

[Add your license here]

## Acknowledgments

- Data provided by [FRED](https://fred.stlouisfed.org/), Federal Reserve Bank of St. Louis
- Based on PID control theory

