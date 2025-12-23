"""FRED API integration for fetching economic data."""

import os
import pandas as pd
from typing import Optional
from dotenv import load_dotenv
import requests

# Load environment variables
load_dotenv()

FRED_API_BASE_URL = "https://api.stlouisfed.org/fred/series/observations"


def get_fred_api_key() -> str:
    """Get FRED API key from environment variable."""
    api_key = os.getenv("FRED_API_KEY")
    if not api_key:
        raise ValueError(
            "FRED_API_KEY not found in environment variables. "
            "Please set it in your .env file or export it as an environment variable. "
            "Get your API key from: https://fred.stlouisfed.org/docs/api/api_key.html"
        )
    return api_key


def fetch_fred_series(
    series_id: str,
    api_key: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    file_type: str = "json"
) -> pd.DataFrame:
    """
    Fetch economic data series from FRED API.
    
    Args:
        series_id: FRED series ID (e.g., 'UNRATE', 'DFF', 'CORESTICKM159SFRBATL')
        api_key: FRED API key (if None, will try to get from environment)
        start_date: Start date in YYYY-MM-DD format (optional)
        end_date: End date in YYYY-MM-DD format (optional)
        file_type: Response format ('json' or 'xml')
    
    Returns:
        DataFrame with columns: 'observation_date' and the series value column
    """
    if api_key is None:
        api_key = get_fred_api_key()
    
    params = {
        "series_id": series_id,
        "api_key": api_key,
        "file_type": file_type
    }
    
    if start_date:
        params["observation_start"] = start_date
    if end_date:
        params["observation_end"] = end_date
    
    try:
        response = requests.get(FRED_API_BASE_URL, params=params, timeout=30)
        response.raise_for_status()
        
        data = response.json()
        
        if "observations" not in data:
            raise ValueError(f"No observations found for series {series_id}")
        
        # Convert to DataFrame
        df = pd.DataFrame(data["observations"])
        
        # Convert date column
        df["observation_date"] = pd.to_datetime(df["date"])
        
        # Get the value column (usually 'value')
        value_col = "value"
        if value_col not in df.columns:
            raise ValueError(f"Expected 'value' column not found in response for {series_id}")
        
        # Filter out rows with '.' (missing data) and convert to float
        df = df[df[value_col] != "."].copy()
        df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
        df = df.dropna(subset=[value_col])
        
        # Rename value column to series_id for clarity
        df = df.rename(columns={value_col: series_id})
        
        # Select only relevant columns
        df = df[["observation_date", series_id]].copy()
        
        return df
    
    except requests.exceptions.RequestException as e:
        raise ConnectionError(f"Failed to fetch data from FRED API: {e}")
    except (KeyError, ValueError) as e:
        raise ValueError(f"Error processing FRED API response: {e}")


def fetch_all_economic_data(
    api_key: Optional[str] = None,
    cache_dir: Optional[str] = None,
    use_cache: bool = True
) -> dict[str, pd.DataFrame]:
    """
    Fetch all required economic data series from FRED API.
    
    Args:
        api_key: FRED API key (if None, will try to get from environment)
        cache_dir: Directory to cache data files (optional)
        use_cache: Whether to use cached data if available
    
    Returns:
        Dictionary mapping series names to DataFrames:
        - 'unemployment': UNRATE series
        - 'federal_funds': DFF series
        - 'inflation': CORESTICKM159SFRBATL series
    """
    series_mapping = {
        "unemployment": "UNRATE",
        "federal_funds": "DFF",
        "inflation": "CORESTICKM159SFRBATL"
    }
    
    data = {}
    
    for name, series_id in series_mapping.items():
        cache_path = None
        if cache_dir and use_cache:
            os.makedirs(cache_dir, exist_ok=True)
            cache_path = os.path.join(cache_dir, f"{series_id}.csv")
            
            # Try to load from cache
            if os.path.exists(cache_path):
                try:
                    df = pd.read_csv(cache_path)
                    df["observation_date"] = pd.to_datetime(df["observation_date"])
                    data[name] = df
                    print(f"Loaded {name} from cache: {cache_path}")
                    continue
                except Exception as e:
                    print(f"Warning: Failed to load cache for {name}: {e}")
        
        # Fetch from API
        print(f"Fetching {name} ({series_id}) from FRED API...")
        df = fetch_fred_series(series_id, api_key=api_key)
        
        # Save to cache if cache_dir is provided
        if cache_path:
            try:
                df.to_csv(cache_path, index=False)
                print(f"Cached {name} to {cache_path}")
            except Exception as e:
                print(f"Warning: Failed to cache {name}: {e}")
        
        data[name] = df
    
    return data

