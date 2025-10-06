import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Tuple, Optional
import logging
from database import db

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataPipeline:
    """Handle data fetching, preprocessing, and feature engineering"""
    
    def __init__(self, symbol: str):
        self.symbol = symbol
        self.ticker = yf.Ticker(symbol)
    
    def fetch_historical_data(self, period: str = '2y', interval: str = '1h') -> pd.DataFrame:
        """Fetch historical data from Yahoo Finance"""
        try:
            logger.info(f"Fetching data for {self.symbol} with period={period}, interval={interval}")
            df = self.ticker.history(period=period, interval=interval)
            
            if df.empty:
                raise ValueError(f"No data found for {self.symbol}")
            
            # Save to database
            db.save_historical_data(self.symbol, df)
            logger.info(f"Saved {len(df)} records to database")
            
            return df
        
        except Exception as e:
            logger.error(f"Error fetching data: {str(e)}")
            # Try to get from database
            return db.get_historical_data(self.symbol, days=730)
    
    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and preprocess the data"""
        df = df.copy()
        
        # Handle missing values
        df.fillna(method='ffill', inplace=True)
        df.fillna(method='bfill', inplace=True)
        
        # Remove any remaining NaN
        df.dropna(inplace=True)
        
        # Ensure proper column names
        df.columns = [col.capitalize() if col.lower() in ['open', 'high', 'low', 'close', 'volume'] 
                     else col for col in df.columns]
        
        # Sort by index
        df.sort_index(inplace=True)
        
        return df
    
    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add technical indicators as features"""
        df = df.copy()
        
        # Moving Averages
        df['MA_7'] = df['Close'].rolling(window=7).mean()
        df['MA_21'] = df['Close'].rolling(window=21).mean()
        df['MA_50'] = df['Close'].rolling(window=50).mean()
        
        # Exponential Moving Averages
        df['EMA_12'] = df['Close'].ewm(span=12, adjust=False).mean()
        df['EMA_26'] = df['Close'].ewm(span=26, adjust=False).mean()
        
        # MACD
        df['MACD'] = df['EMA_12'] - df['EMA_26']
        df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
        
        # RSI
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # Bollinger Bands
        df['BB_Middle'] = df['Close'].rolling(window=20).mean()
        bb_std = df['Close'].rolling(window=20).std()
        df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
        df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)
        
        # Volume indicators
        df['Volume_MA'] = df['Volume'].rolling(window=20).mean()
        df['Volume_Ratio'] = df['Volume'] / df['Volume_MA']
        
        # Price momentum
        df['Momentum'] = df['Close'] - df['Close'].shift(10)
        
        # Rate of Change
        df['ROC'] = ((df['Close'] - df['Close'].shift(10)) / df['Close'].shift(10)) * 100
        
        # Average True Range (ATR)
        high_low = df['High'] - df['Low']
        high_close = np.abs(df['High'] - df['Close'].shift())
        low_close = np.abs(df['Low'] - df['Close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        df['ATR'] = true_range.rolling(14).mean()
        
        # Drop NaN values created by rolling windows
        df.dropna(inplace=True)
        
        return df
    
    def create_sequences(self, data: np.ndarray, sequence_length: int, 
                        forecast_horizon: int) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for time series prediction"""
        X, y = [], []
        
        for i in range(len(data) - sequence_length - forecast_horizon + 1):
            X.append(data[i:(i + sequence_length)])
            y.append(data[i + sequence_length:i + sequence_length + forecast_horizon, 3])  # Close price
        
        return np.array(X), np.array(y)
    
    def prepare_data_for_model(self, df: pd.DataFrame, sequence_length: int = 60,
                               forecast_horizon: int = 24, train_split: float = 0.8):
        """Prepare data for model training"""
        # Select features
        feature_columns = ['Open', 'High', 'Low', 'Close', 'Volume',
                          'MA_7', 'MA_21', 'MA_50', 'EMA_12', 'EMA_26',
                          'MACD', 'MACD_Signal', 'RSI', 'BB_Middle', 
                          'BB_Upper', 'BB_Lower', 'Volume_Ratio', 
                          'Momentum', 'ROC', 'ATR']
        
        # Filter to available columns
        feature_columns = [col for col in feature_columns if col in df.columns]
        
        data = df[feature_columns].values
        
        # Normalize data
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data)
        
        # Create sequences
        X, y = self.create_sequences(data_scaled, sequence_length, forecast_horizon)
        
        # Split data
        split_idx = int(len(X) * train_split)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        return {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'scaler': scaler,
            'feature_columns': feature_columns,
            'data_scaled': data_scaled
        }
    
    def inverse_transform_predictions(self, predictions: np.ndarray, 
                                     scaler, feature_idx: int = 3) -> np.ndarray:
        """Convert normalized predictions back to original scale"""
        # Create dummy array with same shape as original features
        dummy = np.zeros((predictions.shape[0], scaler.n_features_in_))
        dummy[:, feature_idx] = predictions.flatten()
        
        # Inverse transform
        inversed = scaler.inverse_transform(dummy)
        
        return inversed[:, feature_idx]
    
    def get_latest_data(self, sequence_length: int = 60) -> Tuple[np.ndarray, pd.DataFrame]:
        """Get latest data for real-time prediction"""
        # Fetch recent data
        df = self.fetch_historical_data(period='3mo', interval='1h')
        df = self.preprocess_data(df)
        df = self.add_technical_indicators(df)
        
        # Get last sequence_length points
        feature_columns = ['Open', 'High', 'Low', 'Close', 'Volume',
                          'MA_7', 'MA_21', 'MA_50', 'EMA_12', 'EMA_26',
                          'MACD', 'MACD_Signal', 'RSI', 'BB_Middle', 
                          'BB_Upper', 'BB_Lower', 'Volume_Ratio', 
                          'Momentum', 'ROC', 'ATR']
        
        feature_columns = [col for col in feature_columns if col in df.columns]
        
        latest_data = df[feature_columns].tail(sequence_length).values
        
        return latest_data, df
    
    def update_data(self):
        """Periodic data update"""
        try:
            self.fetch_historical_data(period='5d', interval='1h')
            logger.info(f"Data updated successfully for {self.symbol}")
        except Exception as e:
            logger.error(f"Error updating data: {str(e)}")