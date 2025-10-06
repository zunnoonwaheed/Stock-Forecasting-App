import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Dict, List
import pandas as pd

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate evaluation metrics for predictions"""
    
    # Flatten arrays if needed
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    
    # RMSE
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    # MAE
    mae = mean_absolute_error(y_true, y_pred)
    
    # MAPE (Mean Absolute Percentage Error)
    # Add small epsilon to avoid division by zero
    epsilon = 1e-10
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + epsilon))) * 100
    
    # R² Score
    r2 = r2_score(y_true, y_pred)
    
    # Direction Accuracy (for stock prediction)
    if len(y_true) > 1:
        direction_true = np.diff(y_true) > 0
        direction_pred = np.diff(y_pred) > 0
        direction_accuracy = np.mean(direction_true == direction_pred) * 100
    else:
        direction_accuracy = 0.0
    
    return {
        'rmse': float(rmse),
        'mae': float(mae),
        'mape': float(mape),
        'r2': float(r2),
        'direction_accuracy': float(direction_accuracy)
    }

def prepare_candlestick_data(df: pd.DataFrame) -> List[Dict]:
    """Convert DataFrame to candlestick chart format"""
    # Make a copy to avoid modifying original
    df_copy = df.copy()
    
    # Reset index to make it a column
    df_copy = df_copy.reset_index()
    
    candlestick_data = []
    
    for idx, row in df_copy.iterrows():
        # Try to get timestamp from different possible column names
        timestamp = None
        
        if 'Date' in df_copy.columns:
            timestamp = pd.to_datetime(row['Date'])
        elif 'Datetime' in df_copy.columns:
            timestamp = pd.to_datetime(row['Datetime'])
        elif 'index' in df_copy.columns:
            timestamp = pd.to_datetime(row['index'])
        elif 'Timestamp' in df_copy.columns:
            timestamp = pd.to_datetime(row['Timestamp'])
        else:
            # Use the original index
            try:
                timestamp = pd.to_datetime(df.index[idx])
            except:
                # If all else fails, use current index position
                timestamp = pd.Timestamp.now() + pd.Timedelta(hours=idx)
        
        # Ensure timestamp is a pandas Timestamp
        if not isinstance(timestamp, pd.Timestamp):
            timestamp = pd.to_datetime(timestamp)
        
        # Create candlestick data point
        try:
            candlestick_data.append({
                'x': timestamp.isoformat(),
                'open': float(row['Open']) if pd.notna(row['Open']) else 0.0,
                'high': float(row['High']) if pd.notna(row['High']) else 0.0,
                'low': float(row['Low']) if pd.notna(row['Low']) else 0.0,
                'close': float(row['Close']) if pd.notna(row['Close']) else 0.0,
                'volume': int(row['Volume']) if 'Volume' in row and pd.notna(row['Volume']) else 0
            })
        except Exception as e:
            # Skip this row if there's an error
            print(f"Error processing row {idx}: {e}")
            continue
    
    return candlestick_data

def prepare_prediction_overlay(predictions: np.ndarray, 
                               timestamps: List[str]) -> List[Dict]:
    """Prepare prediction data for overlay on candlestick chart"""
    prediction_data = []
    
    for ts, pred in zip(timestamps, predictions):
        try:
            prediction_data.append({
                'x': ts,
                'y': float(pred)
            })
        except Exception as e:
            print(f"Error preparing prediction point: {e}")
            continue
    
    return prediction_data

def generate_future_timestamps(last_timestamp: pd.Timestamp, 
                              num_periods: int, 
                              freq: str = '1H') -> List[str]:
    """Generate future timestamps for predictions"""
    try:
        # Ensure last_timestamp is a pandas Timestamp
        if not isinstance(last_timestamp, pd.Timestamp):
            last_timestamp = pd.to_datetime(last_timestamp)
        
        # Generate future dates
        future_dates = pd.date_range(
            start=last_timestamp + pd.Timedelta(hours=1),
            periods=num_periods,
            freq=freq
        )
        
        # Convert to ISO format strings
        return [dt.isoformat() for dt in future_dates]
    
    except Exception as e:
        print(f"Error generating timestamps: {e}")
        # Return empty list or current time-based timestamps
        return [(pd.Timestamp.now() + pd.Timedelta(hours=i)).isoformat() 
                for i in range(1, num_periods + 1)]

def format_response(success: bool, data=None, message: str = "", error: str = "") -> Dict:
    """Standardized API response format"""
    response = {
        'success': success,
        'message': message,
        'timestamp': pd.Timestamp.now().isoformat()
    }
    
    if success and data is not None:
        response['data'] = data
    
    if not success and error:
        response['error'] = error
    
    return response

def validate_symbol(symbol: str) -> bool:
    """Validate stock symbol format"""
    import re
    
    if not symbol:
        return False
    
    # Convert to uppercase
    symbol = symbol.upper()
    
    # Basic validation: 1-5 uppercase letters, optionally followed by dot and more letters
    # Also supports formats like BTC-USD
    pattern = r'^[A-Z]{1,5}(\.[A-Z]{1,2})?$|^[A-Z]{1,5}-[A-Z]{1,5}$|^\^[A-Z]{1,5}$'
    
    return bool(re.match(pattern, symbol))

def get_horizon_hours(horizon: str) -> int:
    """Convert horizon string to number of hours"""
    horizon_map = {
        '1hr': 1,
        '3hrs': 3,
        '24hrs': 24,
        '72hrs': 72,
        '1h': 1,
        '3h': 3,
        '24h': 24,
        '72h': 72,
        '1 hour': 1,
        '3 hours': 3,
        '24 hours': 24,
        '72 hours': 72
    }
    
    # Convert to lowercase for matching
    horizon_lower = horizon.lower()
    
    return horizon_map.get(horizon_lower, 24)

class ModelRegistry:
    """Registry to keep track of loaded models"""
    
    def __init__(self):
        self._models = {}
    
    def register(self, name: str, model):
        """Register a model"""
        self._models[name] = model
        print(f"Model '{name}' registered in registry")
    
    def get(self, name: str):
        """Get a registered model"""
        return self._models.get(name)
    
    def list_models(self) -> List[str]:
        """List all registered models"""
        return list(self._models.keys())
    
    def remove(self, name: str):
        """Remove a model from registry"""
        if name in self._models:
            del self._models[name]
            print(f"Model '{name}' removed from registry")
    
    def clear(self):
        """Clear all models from registry"""
        self._models.clear()
        print("All models cleared from registry")
    
    def __len__(self):
        """Return number of registered models"""
        return len(self._models)
    
    def __contains__(self, name: str):
        """Check if model is registered"""
        return name in self._models

# Global model registry instance
model_registry = ModelRegistry()


# Additional utility functions for data processing

def normalize_prices(prices: np.ndarray) -> tuple:
    """
    Normalize price data to 0-1 range
    Returns: (normalized_prices, min_val, max_val)
    """
    min_val = np.min(prices)
    max_val = np.max(prices)
    
    if max_val - min_val == 0:
        return prices, min_val, max_val
    
    normalized = (prices - min_val) / (max_val - min_val)
    return normalized, min_val, max_val

def denormalize_prices(normalized_prices: np.ndarray, min_val: float, max_val: float) -> np.ndarray:
    """
    Convert normalized prices back to original scale
    """
    return normalized_prices * (max_val - min_val) + min_val

def calculate_returns(prices: np.ndarray) -> np.ndarray:
    """
    Calculate simple returns from prices
    """
    if len(prices) < 2:
        return np.array([])
    
    returns = np.diff(prices) / prices[:-1]
    return returns

def calculate_log_returns(prices: np.ndarray) -> np.ndarray:
    """
    Calculate logarithmic returns from prices
    """
    if len(prices) < 2:
        return np.array([])
    
    log_returns = np.log(prices[1:] / prices[:-1])
    return log_returns

def moving_average(data: np.ndarray, window: int) -> np.ndarray:
    """
    Calculate simple moving average
    """
    if len(data) < window:
        return data
    
    return np.convolve(data, np.ones(window), 'valid') / window

def exponential_moving_average(data: np.ndarray, span: int) -> np.ndarray:
    """
    Calculate exponential moving average
    """
    alpha = 2 / (span + 1)
    ema = np.zeros_like(data)
    ema[0] = data[0]
    
    for i in range(1, len(data)):
        ema[i] = alpha * data[i] + (1 - alpha) * ema[i-1]
    
    return ema

def detect_outliers(data: np.ndarray, threshold: float = 3.0) -> np.ndarray:
    """
    Detect outliers using z-score method
    Returns boolean array where True indicates outlier
    """
    if len(data) == 0:
        return np.array([], dtype=bool)
    
    mean = np.mean(data)
    std = np.std(data)
    
    if std == 0:
        return np.zeros(len(data), dtype=bool)
    
    z_scores = np.abs((data - mean) / std)
    return z_scores > threshold

def remove_outliers(data: np.ndarray, threshold: float = 3.0) -> np.ndarray:
    """
    Remove outliers from data using z-score method
    """
    outliers = detect_outliers(data, threshold)
    return data[~outliers]

def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    Safely divide two numbers, returning default if denominator is zero
    """
    if denominator == 0 or np.isnan(denominator) or np.isinf(denominator):
        return default
    
    result = numerator / denominator
    
    if np.isnan(result) or np.isinf(result):
        return default
    
    return result

def clip_predictions(predictions: np.ndarray, min_val: float = None, max_val: float = None) -> np.ndarray:
    """
    Clip prediction values to reasonable range
    """
    if min_val is not None:
        predictions = np.maximum(predictions, min_val)
    
    if max_val is not None:
        predictions = np.minimum(predictions, max_val)
    
    return predictions

def smooth_predictions(predictions: np.ndarray, window: int = 3) -> np.ndarray:
    """
    Smooth predictions using moving average
    """
    if len(predictions) < window:
        return predictions
    
    kernel = np.ones(window) / window
    smoothed = np.convolve(predictions, kernel, mode='same')
    
    return smoothed