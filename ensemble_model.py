import numpy as np
from typing import List, Dict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EnsembleForecaster:
    """Ensemble model combining multiple forecasters"""
    
    def __init__(self, models: List = None, weights: List[float] = None):
        """
        Initialize ensemble forecaster
        
        Args:
            models: List of trained model objects
            weights: List of weights for each model (must sum to 1)
        """
        self.models = models if models is not None else []
        self.weights = weights
        self.performance_weights = None
        
        if self.weights is not None and len(self.weights) != len(self.models):
            raise ValueError("Number of weights must match number of models")
        
        if self.weights is not None and not np.isclose(sum(self.weights), 1.0):
            logger.warning("Weights don't sum to 1.0, normalizing...")
            self.weights = [w / sum(self.weights) for w in self.weights]
    
    def add_model(self, model, weight: float = None):
        """Add a model to the ensemble"""
        self.models.append(model)
        
        if weight is not None:
            if self.weights is None:
                self.weights = []
            self.weights.append(weight)
            
            # Normalize weights
            if len(self.weights) == len(self.models):
                self.weights = [w / sum(self.weights) for w in self.weights]
    
    def predict(self, X: np.ndarray, method: str = 'weighted_average') -> np.ndarray:
        """
        Make ensemble predictions
        
        Args:
            X: Input data
            method: 'weighted_average', 'simple_average', 'median', or 'stacking'
        """
        if len(self.models) == 0:
            raise ValueError("No models in ensemble")
        
        # Get predictions from all models
        predictions = []
        for model in self.models:
            try:
                pred = model.predict(X)
                predictions.append(pred)
            except Exception as e:
                logger.error(f"Error in model prediction: {str(e)}")
                continue
        
        if len(predictions) == 0:
            raise ValueError("No valid predictions from any model")
        
        predictions = np.array(predictions)
        
        # Combine predictions based on method
        if method == 'simple_average':
            return np.mean(predictions, axis=0)
        
        elif method == 'median':
            return np.median(predictions, axis=0)
        
        elif method == 'weighted_average':
            if self.weights is None:
                # Use equal weights
                return np.mean(predictions, axis=0)
            else:
                weights = np.array(self.weights[:len(predictions)])
                return np.average(predictions, axis=0, weights=weights)
        
        elif method == 'performance_weighted':
            if self.performance_weights is None:
                logger.warning("Performance weights not calculated, using simple average")
                return np.mean(predictions, axis=0)
            else:
                weights = np.array(self.performance_weights[:len(predictions)])
                return np.average(predictions, axis=0, weights=weights)
        
        else:
            raise ValueError(f"Unknown ensemble method: {method}")
    
    def calculate_performance_weights(self, X_val: np.ndarray, y_val: np.ndarray):
        """Calculate weights based on validation performance"""
        from utils import calculate_metrics
        
        errors = []
        for model in self.models:
            try:
                pred = model.predict(X_val)
                metrics = calculate_metrics(y_val, pred)
                # Use inverse of RMSE as weight (better performance = higher weight)
                errors.append(1.0 / (metrics['rmse'] + 1e-6))
            except Exception as e:
                logger.error(f"Error calculating performance: {str(e)}")
                errors.append(0.0)
        
        # Normalize to sum to 1
        total_error = sum(errors)
        self.performance_weights = [e / total_error for e in errors]
        
        logger.info(f"Performance weights calculated: {self.performance_weights}")
        import os
        os.makedirs("saved_models", exist_ok=True)
        self.save_ensemble("saved_models/ensemble_model")
        print("✅ Ensemble model saved successfully at saved_models/ensemble_model_metadata.pkl")
        return self.performance_weights
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray, 
                 methods: List[str] = None) -> Dict:
        """Evaluate ensemble with different combination methods"""
        if methods is None:
            methods = ['simple_average', 'weighted_average', 'median']
        
        from utils import calculate_metrics
        
        results = {}
        
        for method in methods:
            try:
                predictions = self.predict(X_test, method=method)
                metrics = calculate_metrics(y_test, predictions)
                
                results[method] = {
                    'predictions': predictions,
                    'metrics': metrics
                }
            except Exception as e:
                logger.error(f"Error evaluating method {method}: {str(e)}")
        
        # Find best method
        best_method = min(results.keys(), key=lambda k: results[k]['metrics']['rmse'])
        results['best_method'] = best_method
        
        return results
    
    def get_individual_predictions(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """Get predictions from each individual model"""
        individual_preds = {}
        
        for i, model in enumerate(self.models):
            try:
                model_name = getattr(model, '__class__', type(model)).__name__
                pred = model.predict(X)
                individual_preds[f"{model_name}_{i}"] = pred
            except Exception as e:
                logger.error(f"Error getting prediction from model {i}: {str(e)}")
        
        return individual_preds
    
    def get_model_info(self) -> Dict:
        """Get information about ensemble models"""
        models_info = []
        
        for i, model in enumerate(self.models):
            try:
                if hasattr(model, 'get_model_info'):
                    info = model.get_model_info()
                else:
                    info = {
                        'model_type': type(model).__name__,
                        'index': i
                    }
                models_info.append(info)
            except Exception as e:
                logger.error(f"Error getting info from model {i}: {str(e)}")
        
        return {
            'ensemble_type': 'Multi-Model Ensemble',
            'num_models': len(self.models),
            'weights': self.weights,
            'performance_weights': self.performance_weights,
            'models': models_info
        }
    
    def save_ensemble(self, filepath_prefix: str):
        """Save all models in the ensemble"""
        import os
        import joblib
        
        os.makedirs(os.path.dirname(filepath_prefix), exist_ok=True)
        
        # Save ensemble metadata
        metadata = {
            'num_models': len(self.models),
            'weights': self.weights,
            'performance_weights': self.performance_weights
        }
        joblib.dump(metadata, f"{filepath_prefix}_metadata.pkl")
        
        # Save each model
        for i, model in enumerate(self.models):
            try:
                if hasattr(model, 'save_model'):
                    model.save_model(f"{filepath_prefix}_model_{i}.pt")
            except Exception as e:
                logger.error(f"Error saving model {i}: {str(e)}")
        
        logger.info(f"Ensemble saved to {filepath_prefix}")
    
    def load_ensemble(self, filepath_prefix: str, models: List):
        """Load ensemble with pre-initialized models"""
        import joblib
        
        # Load metadata
        metadata = joblib.load(f"{filepath_prefix}_metadata.pkl")
        self.weights = metadata['weights']
        self.performance_weights = metadata['performance_weights']
        
        # Load models
        self.models = []
        for i, model in enumerate(models):
            try:
                if hasattr(model, 'load_model'):
                    model.load_model(f"{filepath_prefix}_model_{i}.pt")
                    self.models.append(model)
            except Exception as e:
                logger.error(f"Error loading model {i}: {str(e)}")
        
        logger.info(f"Ensemble loaded from {filepath_prefix}")

def load_saved_ensemble(models: list, prefix: str = "saved_models/ensemble_model") -> "EnsembleForecaster":
    """
    Reloads an EnsembleForecaster from the default saved prefix.
    Provide pre-initialized 'models' with matching order/architecture for loading.
    """
    ens = EnsembleForecaster(models=models)
    ens.load_ensemble(prefix, models=models)
    print(f"🔁 Ensemble loaded from {prefix}_metadata.pkl and component weights")
    return ens
