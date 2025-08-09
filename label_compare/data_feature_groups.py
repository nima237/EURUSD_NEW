import pandas as pd
import numpy as np

def extract_price_tech_features(df):
    """
    Extract Price + Technical features only
    Price: EURUSD OHLCV (indices 1-5)
    Technical: Technical indicators (indices 32-73)
    Total: 47 features
    """
    # Price features (EURUSD OHLCV) - indices 1-5 (0-based: 0-4)
    price_features = df.iloc[:, 0:5]  # First 5 columns
    
    # Technical features (indices 32-73) - 0-based: 31-72
    tech_features = df.iloc[:, 31:73]  # Columns 32-73
    
    # Combine
    combined = pd.concat([price_features, tech_features], axis=1)
    
    print(f"Price+Tech features: {combined.shape[1]} features")
    print(f"Price features: {price_features.shape[1]} (EURUSD OHLCV)")
    print(f"Technical features: {tech_features.shape[1]} (SMA, EMA, RSI, MACD, etc.)")
    
    return combined

def extract_price_fund_features(df):
    """
    Extract Price + Fundamental features only
    Price: EURUSD OHLCV (indices 1-5)
    Fundamental: Market/Rates/Fundamentals (indices 6-31)
    Total: 31 features
    """
    # Price features (EURUSD OHLCV) - indices 1-5 (0-based: 0-4)
    price_features = df.iloc[:, 0:5]  # First 5 columns
    
    # Fundamental features (indices 6-31) - 0-based: 5-30
    fund_features = df.iloc[:, 5:31]  # Columns 6-31
    
    # Combine
    combined = pd.concat([price_features, fund_features], axis=1)
    
    print(f"Price+Fund features: {combined.shape[1]} features")
    print(f"Price features: {price_features.shape[1]} (EURUSD OHLCV)")
    print(f"Fundamental features: {fund_features.shape[1]} (VIX, DXY, Rates, Economic data)")
    
    return combined

def extract_price_sent_features(df):
    """
    Extract Price + News Sentiment features only
    Price: EURUSD OHLCV (indices 1-5)
    Sentiment: News sentiment (indices 74-88)
    Total: 20 features
    """
    # Price features (EURUSD OHLCV) - indices 1-5 (0-based: 0-4)
    price_features = df.iloc[:, 0:5]  # First 5 columns
    
    # Sentiment features (indices 74-88) - 0-based: 73-87
    sent_features = df.iloc[:, 73:88]  # Columns 74-88
    
    # Combine
    combined = pd.concat([price_features, sent_features], axis=1)
    
    print(f"Price+Sent features: {combined.shape[1]} features")
    print(f"Price features: {price_features.shape[1]} (EURUSD OHLCV)")
    print(f"Sentiment features: {sent_features.shape[1]} (News sentiment indicators)")
    
    return combined

def load_feature_group_data(csv_path, feature_group='price_tech'):
    """
    Load data with specific feature groups
    feature_group: 'price_tech', 'price_fund', 'price_sent'
    """
    # Load full dataset
    df = pd.read_csv(csv_path)
    
    # Remove DATE column if present (but keep track of it for later)
    date_col = None
    if 'DATE' in df.columns:
        date_col = df['DATE'].copy()
        df = df.drop('DATE', axis=1)
    
    print(f"Original dataset: {df.shape[1]} features")
    
    # Extract specific feature group
    if feature_group == 'price_tech':
        result_df = extract_price_tech_features(df)
    elif feature_group == 'price_fund':
        result_df = extract_price_fund_features(df)
    elif feature_group == 'price_sent':
        result_df = extract_price_sent_features(df)
    else:
        raise ValueError(f"Unknown feature group: {feature_group}")
    
    # Add DATE column back if it existed
    if date_col is not None:
        result_df.insert(0, 'DATE', date_col)
    
    return result_df 