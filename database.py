from pymongo import MongoClient, ASCENDING, DESCENDING
from datetime import datetime, timedelta
import redis
import json
import pandas as pd
from typing import List, Dict, Optional
from config import Config
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Database:
    """Database handler for MongoDB and Redis"""
    
    def __init__(self):
        try:
            # MongoDB connection
            self.mongo_client = MongoClient(Config.MONGO_URI)
            self.db = self.mongo_client[Config.MONGO_DB_NAME]
            
            # Collections
            self.historical_data = self.db['historical_data']
            self.predictions = self.db['predictions']
            self.model_metadata = self.db['model_metadata']
            
            # Test connection
            self.mongo_client.server_info()
            logger.info("MongoDB connected successfully")
            
        except Exception as e:
            logger.error(f"MongoDB connection failed: {str(e)}")
            logger.warning("Running without MongoDB - data will not be persisted")
            self.mongo_client = None
            self.db = None
        
        try:
            # Redis connection
            self.redis_client = redis.Redis(
                host=Config.REDIS_HOST,
                port=Config.REDIS_PORT,
                db=Config.REDIS_DB,
                decode_responses=True
            )
            # Test connection
            self.redis_client.ping()
            logger.info("Redis connected successfully")
            
        except Exception as e:
            logger.error(f"Redis connection failed: {str(e)}")
            logger.warning("Running without Redis - caching disabled")
            self.redis_client = None
        
        # Create indexes if MongoDB is available
        if self.mongo_client:
            self._create_indexes()
    
    def _create_indexes(self):
        """Create database indexes for optimal performance"""
        try:
            self.historical_data.create_index([('symbol', ASCENDING), ('timestamp', DESCENDING)])
            self.predictions.create_index([('symbol', ASCENDING), ('prediction_time', DESCENDING)])
            self.model_metadata.create_index([('model_name', ASCENDING), ('version', DESCENDING)])
            logger.info("Database indexes created")
        except Exception as e:
            logger.error(f"Error creating indexes: {str(e)}")
    
    def save_historical_data(self, symbol: str, data: pd.DataFrame):
        """Save historical stock data to MongoDB"""
        if not self.mongo_client:
            logger.warning("MongoDB not available, skipping save")
            return 0
            
        try:
            records = data.reset_index().to_dict('records')
            
            for record in records:
                record['symbol'] = symbol
                record['timestamp'] = pd.to_datetime(record.get('Date', record.get('Datetime')))
                record['inserted_at'] = datetime.utcnow()
                
                self.historical_data.update_one(
                    {'symbol': symbol, 'timestamp': record['timestamp']},
                    {'$set': record},
                    upsert=True
                )
            
            if self.redis_client:
                self.redis_client.delete(f'historical:{symbol}')
            
            return len(records)
        except Exception as e:
            logger.error(f"Error saving historical data: {str(e)}")
            return 0
    
    def get_historical_data(self, symbol: str, days: int = 365) -> pd.DataFrame:
        """Retrieve historical data from MongoDB"""
        # Try cache first
        if self.redis_client:
            try:
                cache_key = f'historical:{symbol}:{days}'
                cached = self.redis_client.get(cache_key)
                
                if cached:
                    return pd.read_json(cached)
            except Exception as e:
                logger.error(f"Redis error: {str(e)}")
        
        # Query MongoDB
        if not self.mongo_client:
            return pd.DataFrame()
            
        try:
            start_date = datetime.utcnow() - timedelta(days=days)
            cursor = self.historical_data.find(
                {
                    'symbol': symbol,
                    'timestamp': {'$gte': start_date}
                }
            ).sort('timestamp', ASCENDING)
            
            df = pd.DataFrame(list(cursor))
            
            if not df.empty:
                df.set_index('timestamp', inplace=True)
                df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
                
                # Cache for 1 hour
                if self.redis_client:
                    try:
                        self.redis_client.setex(cache_key, 3600, df.to_json())
                    except:
                        pass
            
            return df
        except Exception as e:
            logger.error(f"Error getting historical data: {str(e)}")
            return pd.DataFrame()
    
    def save_prediction(self, symbol: str, model_name: str, horizon: str, 
                       predictions: List[Dict], metrics: Dict):
        """Save model predictions to MongoDB"""
        if not self.mongo_client:
            logger.warning("MongoDB not available, skipping save")
            return None
            
        try:
            prediction_doc = {
                'symbol': symbol,
                'model_name': model_name,
                'horizon': horizon,
                'predictions': predictions,
                'metrics': metrics,
                'prediction_time': datetime.utcnow()
            }
            
            result = self.predictions.insert_one(prediction_doc)
            
            # Cache latest prediction
            if self.redis_client:
                try:
                    cache_key = f'prediction:{symbol}:{model_name}:{horizon}'
                    self.redis_client.setex(cache_key, 1800, json.dumps(prediction_doc, default=str))
                except:
                    pass
            
            return str(result.inserted_id)
        except Exception as e:
            logger.error(f"Error saving prediction: {str(e)}")
            return None
    
    def get_latest_prediction(self, symbol: str, model_name: str, horizon: str) -> Optional[Dict]:
        """Get the most recent prediction"""
        # Try cache first
        if self.redis_client:
            try:
                cache_key = f'prediction:{symbol}:{model_name}:{horizon}'
                cached = self.redis_client.get(cache_key)
                
                if cached:
                    return json.loads(cached)
            except Exception as e:
                logger.error(f"Redis error: {str(e)}")
        
        # Query MongoDB
        if not self.mongo_client:
            return None
            
        try:
            result = self.predictions.find_one(
                {
                    'symbol': symbol,
                    'model_name': model_name,
                    'horizon': horizon
                },
                sort=[('prediction_time', DESCENDING)]
            )
            
            if result:
                result['_id'] = str(result['_id'])
                if self.redis_client:
                    try:
                        cache_key = f'prediction:{symbol}:{model_name}:{horizon}'
                        self.redis_client.setex(cache_key, 1800, json.dumps(result, default=str))
                    except:
                        pass
            
            return result
        except Exception as e:
            logger.error(f"Error getting prediction: {str(e)}")
            return None
    
    def close(self):
        """Close database connections"""
        if self.mongo_client:
            self.mongo_client.close()
        if self.redis_client:
            self.redis_client.close()

# Singleton instance
db = Database()