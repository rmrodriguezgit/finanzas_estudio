"""
config.py - Configuración centralizada de la aplicación
"""

import os
from datetime import timedelta
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv()

class Config:
    """Configuración base."""
    
    # Seguridad
    SECRET_KEY = os.environ.get('SECRET_KEY', 'dev-key-cambiar-en-produccion')
    SESSION_COOKIE_SECURE = os.environ.get('FLASK_ENV') == 'production'
    SESSION_COOKIE_HTTPONLY = True
    PERMANENT_SESSION_LIFETIME = timedelta(hours=2)
    
    # Límites
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB
    RATE_LIMIT_DEFAULT = "100 per hour"
    
    # API / Datos
    YFINANCE_CACHE_DURATION = int(os.environ.get('CACHE_DURATION', 3600))  # 1 hora
    YFINANCE_MAX_RETRIES = int(os.environ.get('YF_MAX_RETRIES', 3))
    YFINANCE_RETRY_BACKOFF = float(os.environ.get('YF_RETRY_BACKOFF', 1.5))
    YFINANCE_RATE_LIMIT_COOLDOWN = int(os.environ.get('YF_RATE_LIMIT_COOLDOWN', 120))
    API_TIMEOUT = 30
    ALLOW_SAMPLE_DATA = os.environ.get('ALLOW_SAMPLE_DATA', 'true').lower() in ('1', 'true', 'yes')
    
    # Paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    NOTEBOOKS_DIR = os.path.join(BASE_DIR, 'notebooks')
    DATA_CACHE_DIR = os.path.join(BASE_DIR, 'data_cache')
    
    # Tickers permitidos (seguridad)
    ALLOWED_TICKERS = {
        'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'JPM', 
        'JNJ', 'V', 'WMT', 'PG', 'MA', 'HD', 'DIS', 'BAC', 'NFLX', 'ADBE',
        'SPY'
    }


class DevelopmentConfig(Config):
    """Configuración para desarrollo."""
    DEBUG = True
    TESTING = False
    CACHE_TYPE = 'simple'
    

class ProductionConfig(Config):
    """Configuración para producción."""
    DEBUG = False
    TESTING = False
    CACHE_TYPE = 'redis' if os.environ.get('REDIS_URL') else 'simple'
    

class TestingConfig(Config):
    """Configuración para testing."""
    DEBUG = True
    TESTING = True
    CACHE_TYPE = 'null'


# Configuración por entorno
config_by_name = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'testing': TestingConfig
}
