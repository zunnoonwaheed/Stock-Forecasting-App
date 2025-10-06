import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from pmdarima import auto_arima
import warnings
import joblib
import logging
from typing import Tuple, Optional
import os

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ARIMAForecaster:
    """ARIMA model for stock price forecasting"""
    
    def __init__(self, order: Optional[Tuple[int, int, int]] = None):
        """
        Initialize ARIMA model
        
        Args:
            order: (p, d, q) order for ARIMA. If None, auto_arima will be used
        """
        self.order = order
        self.model = None
        self.fitted_model = None
        self.history = []
    
    def find_best_order(self, data: np.ndarray, seasonal: bool = False):
        """Use auto_arima to find best parameters"""
        logger.info("Finding best ARIMA parameters...")
        
        model = auto_arima(
            data,
            start_p=0, max_p=5,
            start_q=0, max_q=5,
            d=None,  # Let auto_arima determine d
            seasonal=seasonal,
            stepwise=True,
            suppress_warnings=True,
            error_action='ignore',
            max_order=10,
            trace=False
        )
        
        self.order = model.order
        logger.info(f"Best ARIMA order found: {self.order}")
        return self.order
    
    def train(self, train_data: np.ndarray, auto_order: bool = True):
        """Train ARIMA model"""
        logger.info(f"Training ARIMA model on {len(train_data)} samples...")
        
        # Find best order if not specified
        if auto_order and self.order is None:
            self.find_best_order(train_data)
        elif self.order is None:
            self.order = (5, 1, 0)  # Default order
        
        # Fit model
        self.model = ARIMA(train_data, order=self.order)
        self.fitted_model = self.model.fit()
        self.history = list(train_data)
        
        logger.info("ARIMA model training completed")
        # Auto-save trained model to saved_models/arima_model.pkl and print confirmation
        os.makedirs("saved_models", exist_ok=True)
        save_path = "saved_models/arima_model.pkl"
        self.save_model(save_path)
        print(f"✅ ARIMA model saved successfully at {save_path}")
        return self.fitted_model.summary()
    
    def predict(self, steps: int = 1) -> np.ndarray:
        """Make predictions"""
        if self.fitted_model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Forecast
        forecast = self.fitted_model.forecast(steps=steps)
        
        return np.array(forecast)
    
    def predict_with_history(self, steps: int = 1) -> np.ndarray:
        """Make predictions and update history for rolling forecast"""
        predictions = []
        
        for _ in range(steps):
            # Fit model on current history
            model = ARIMA(self.history, order=self.order)
            fitted = model.fit()
            
            # Predict next step
            pred = fitted.forecast(steps=1)[0]
            predictions.append(pred)
            
            # Update history
            self.history.append(pred)
        
        return np.array(predictions)
    
    def evaluate(self, test_data: np.ndarray, steps: int = 1) -> dict:
        """Evaluate model on test data"""
        predictions = []
        actuals = []
        
        # Rolling forecast evaluation
        for i in range(0, len(test_data), steps):
            if i + steps > len(test_data):
                break
            
            # Make prediction
            pred = self.predict(steps=steps)
            
            # Store results
            predictions.extend(pred[:steps])
            actuals.extend(test_data[i:i+steps])
            
            # Update history with actual values
            self.history.extend(test_data[i:i+steps])
        
        predictions = np.array(predictions)
        actuals = np.array(actuals)
        
        # Import calculate_metrics here to avoid circular import
        from utils import calculate_metrics
        metrics = calculate_metrics(actuals, predictions)
        
        return {
            'predictions': predictions,
            'actuals': actuals,
            'metrics': metrics
        }
    
    def save_model(self, filepath: str):
        """Save trained model"""
        model_data = {
            'order': self.order,
            'history': self.history,
            'fitted_model': self.fitted_model
        }
        joblib.dump(model_data, filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load trained model"""
        model_data = joblib.load(filepath)
        self.order = model_data['order']
        self.history = model_data['history']
        self.fitted_model = model_data['fitted_model']
        logger.info(f"Model loaded from {filepath}")
    
    def get_model_info(self) -> dict:
        """Get model information"""
        return {
            'model_type': 'ARIMA',
            'order': self.order,
            'num_parameters': len(self.fitted_model.params) if self.fitted_model else 0,
            'aic': float(self.fitted_model.aic) if self.fitted_model else None,
            'bic': float(self.fitted_model.bic) if self.fitted_model else None
        }

# Helper to load back the saved model for testing
def load_saved_model(path: str = "saved_models/arima_model.pkl") -> "ARIMAForecaster":
    model = ARIMAForecaster()
    model.load_model(path)
    print(f"🔁 ARIMA model loaded from {path}")
    return model
