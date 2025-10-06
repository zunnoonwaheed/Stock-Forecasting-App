import pytest
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from models import ARIMAForecaster, LSTMForecaster, TransformerForecaster, EnsembleForecaster

# Test data
@pytest.fixture
def sample_data():
    np.random.seed(42)
    # Generate synthetic time series
    t = np.linspace(0, 100, 1000)
    trend = 0.5 * t
    seasonal = 10 * np.sin(2 * np.pi * t / 50)
    noise = np.random.normal(0, 2, len(t))
    data = trend + seasonal + noise
    return data

@pytest.fixture
def sequence_data():
    np.random.seed(42)
    # Generate sequence data for neural networks
    n_samples = 500
    seq_length = 60
    n_features = 20
    
    X = np.random.randn(n_samples, seq_length, n_features)
    y = np.random.randn(n_samples)
    
    return X, y

# ARIMA Tests
class TestARIMA:
    def test_initialization(self):
        model = ARIMAForecaster(order=(1, 1, 1))
        assert model.order == (1, 1, 1)
        assert model.fitted_model is None
    
    def test_training(self, sample_data):
        model = ARIMAForecaster()
        train_data = sample_data[:800]
        model.train(train_data, auto_order=False)
        assert model.fitted_model is not None
    
    def test_prediction(self, sample_data):
        model = ARIMAForecaster(order=(2, 1, 2))
        train_data = sample_data[:800]
        model.train(train_data, auto_order=False)
        
        predictions = model.predict(steps=10)
        assert len(predictions) == 10
        assert not np.isnan(predictions).any()
    
    def test_evaluation(self, sample_data):
        model = ARIMAForecaster(order=(2, 1, 2))
        train_data = sample_data[:800]
        test_data = sample_data[800:]
        
        model.train(train_data, auto_order=False)
        result = model.evaluate(test_data, steps=1)
        
        assert 'metrics' in result
        assert 'rmse' in result['metrics']
        assert 'mae' in result['metrics']

# LSTM Tests
class TestLSTM:
    def test_initialization(self):
        model = LSTMForecaster(input_size=20, hidden_size=64)
        assert model.model is not None
        assert model.device is not None
    
    def test_training(self, sequence_data):
        X, y = sequence_data
        split = int(len(X) * 0.8)
        X_train, X_val = X[:split], X[split:]
        y_train, y_val = y[:split], y[split:]
        
        model = LSTMForecaster(input_size=20, hidden_size=32)
        model.train(X_train, y_train, X_val, y_val, epochs=2, batch_size=32)
        
        assert len(model.training_losses) > 0
        assert len(model.validation_losses) > 0
    
    def test_prediction(self, sequence_data):
        X, y = sequence_data
        model = LSTMForecaster(input_size=20, hidden_size=32)
        
        # Train briefly
        model.train(X[:400], y[:400], epochs=2, batch_size=32)
        
        # Predict
        predictions = model.predict(X[400:410])
        assert len(predictions) == 10
        assert not np.isnan(predictions).any()
    
    def test_model_info(self):
        model = LSTMForecaster(input_size=20, hidden_size=64, num_layers=2)
        info = model.get_model_info()
        
        assert info['model_type'] == 'LSTM'
        assert 'total_parameters' in info
        assert info['hidden_size'] == 64

# Transformer Tests
class TestTransformer:
    def test_initialization(self):
        model = TransformerForecaster(input_size=20, d_model=64)
        assert model.model is not None
        assert model.device is not None
    
    def test_training(self, sequence_data):
        X, y = sequence_data
        split = int(len(X) * 0.8)
        X_train, X_val = X[:split], X[split:]
        y_train, y_val = y[:split], y[split:]
        
        model = TransformerForecaster(input_size=20, d_model=32, nhead=4)
        model.train(X_train, y_train, X_val, y_val, epochs=2, batch_size=32)
        
        assert len(model.training_losses) > 0
    
    def test_prediction(self, sequence_data):
        X, y = sequence_data
        model = TransformerForecaster(input_size=20, d_model=32, nhead=4)
        
        # Train briefly
        model.train(X[:400], y[:400], epochs=2, batch_size=32)
        
        # Predict
        predictions = model.predict(X[400:410])
        assert len(predictions) == 10
        assert not np.isnan(predictions).any()

# Ensemble Tests
class TestEnsemble:
    def test_initialization(self):
        ensemble = EnsembleForecaster()
        assert len(ensemble.models) == 0
    
    def test_add_model(self, sequence_data):
        X, y = sequence_data
        
        # Create and train models
        lstm = LSTMForecaster(input_size=20, hidden_size=32)
        lstm.train(X[:400], y[:400], epochs=2, batch_size=32)
        
        transformer = TransformerForecaster(input_size=20, d_model=32, nhead=4)
        transformer.train(X[:400], y[:400], epochs=2, batch_size=32)
        
        # Create ensemble
        ensemble = EnsembleForecaster()
        ensemble.add_model(lstm, weight=0.6)
        ensemble.add_model(transformer, weight=0.4)
        
        assert len(ensemble.models) == 2
        assert len(ensemble.weights) == 2
        assert abs(sum(ensemble.weights) - 1.0) < 1e-6
    
    def test_prediction(self, sequence_data):
        X, y = sequence_data
        
        # Create and train models
        lstm = LSTMForecaster(input_size=20, hidden_size=32)
        lstm.train(X[:400], y[:400], epochs=2, batch_size=32)
        
        transformer = TransformerForecaster(input_size=20, d_model=32, nhead=4)
        transformer.train(X[:400], y[:400], epochs=2, batch_size=32)
        
        # Create ensemble and predict
        ensemble = EnsembleForecaster(models=[lstm, transformer])
        predictions = ensemble.predict(X[400:410], method='simple_average')
        
        assert len(predictions) == 10
        assert not np.isnan(predictions).any()
    
    def test_performance_weights(self, sequence_data):
        X, y = sequence_data
        split = int(len(X) * 0.8)
        
        # Create and train models
        lstm = LSTMForecaster(input_size=20, hidden_size=32)
        lstm.train(X[:split], y[:split], epochs=2, batch_size=32)
        
        # Create ensemble
        ensemble = EnsembleForecaster(models=[lstm])
        weights = ensemble.calculate_performance_weights(X[split:], y[split:])
        
        assert len(weights) == 1
        assert abs(sum(weights) - 1.0) < 1e-6

if __name__ == '__main__':
    pytest.main([__file__, '-v'])