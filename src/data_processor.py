"""Data processing and merging functions for economic data."""

import pandas as pd
from typing import Dict


def process_fred_data(data_dict: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """
    Process raw FRED data by converting dates and ensuring proper formatting.
    
    Args:
        data_dict: Dictionary with keys 'unemployment', 'federal_funds', 'inflation'
                  and values as DataFrames
    
    Returns:
        Dictionary with processed DataFrames
    """
    processed = {}
    
    for name, df in data_dict.items():
        df = df.copy()
        if "observation_date" in df.columns:
            df["observation_date"] = pd.to_datetime(df["observation_date"])
        processed[name] = df
    
    return processed


def aggregate_daily_to_monthly(df: pd.DataFrame, date_col: str, value_col: str) -> pd.DataFrame:
    """
    Aggregate daily data to monthly averages.
    
    Args:
        df: DataFrame with daily data
        date_col: Name of the date column
        value_col: Name of the value column to aggregate
    
    Returns:
        DataFrame with monthly aggregated data
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    
    # Group by month and take mean
    monthly_df = df.groupby(df[date_col].dt.to_period("M"))[value_col].mean().reset_index()
    monthly_df[date_col] = monthly_df[date_col].dt.to_timestamp()
    
    return monthly_df


def merge_economic_data(
    unemployment_df: pd.DataFrame,
    inflation_df: pd.DataFrame,
    federal_funds_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Merge unemployment, inflation, and federal funds rate data.
    
    Args:
        unemployment_df: DataFrame with UNRATE column
        inflation_df: DataFrame with CORESTICKM159SFRBATL column
        federal_funds_df: DataFrame with DFF column (can be daily or monthly)
    
    Returns:
        Merged DataFrame with all economic indicators
    """
    # Convert dates to datetime if not already
    unemployment_df = unemployment_df.copy()
    inflation_df = inflation_df.copy()
    federal_funds_df = federal_funds_df.copy()
    
    unemployment_df["observation_date"] = pd.to_datetime(unemployment_df["observation_date"])
    inflation_df["observation_date"] = pd.to_datetime(inflation_df["observation_date"])
    federal_funds_df["observation_date"] = pd.to_datetime(federal_funds_df["observation_date"])
    
    # Check if federal funds rate is daily - if so, aggregate to monthly
    if "DFF" in federal_funds_df.columns:
        # Check if we have multiple entries per month (likely daily data)
        monthly_counts = federal_funds_df.groupby(
            federal_funds_df["observation_date"].dt.to_period("M")
        ).size()
        
        if monthly_counts.max() > 1:
            # Aggregate daily to monthly
            federal_funds_df = aggregate_daily_to_monthly(
                federal_funds_df, "observation_date", "DFF"
            )
    
    # Merge all dataframes
    df_merged = federal_funds_df.merge(
        inflation_df, on="observation_date", how="inner"
    ).merge(
        unemployment_df, on="observation_date", how="inner"
    )
    
    # Rename inflation column for clarity
    if "CORESTICKM159SFRBATL" in df_merged.columns:
        df_merged = df_merged.rename(columns={"CORESTICKM159SFRBATL": "INF"})
    
    return df_merged

