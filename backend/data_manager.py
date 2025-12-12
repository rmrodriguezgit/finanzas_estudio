"""
backend/data_manager.py - Gestor de datos financieros (Unidad 1)
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import json
import os
from typing import Dict, List, Optional, Tuple
import hashlib
import pickle
import time
from config import Config
from backend.yfinance_utils import RateLimitState, is_rate_limit_error


class DataManager:
    """
    Clase para gestión y caché de datos financieros.
    Implementa funcionalidades de la Unidad 1 del temario.
    """
    
    def __init__(self, cache_dir: str = None):
        """
        Inicializar gestor de datos.
        
        Args:
            cache_dir: Directorio para caché de datos (opcional)
        """
        self.cache_dir = cache_dir or Config.DATA_CACHE_DIR
        self.in_memory_cache: Dict[str, Tuple[datetime, pd.DataFrame]] = {}
        self.cache_duration = timedelta(seconds=Config.YFINANCE_CACHE_DURATION)
        self.allow_sample_data = getattr(Config, 'ALLOW_SAMPLE_DATA', True)
        self.max_retries = max(1, int(getattr(Config, 'YFINANCE_MAX_RETRIES', 3)))
        self.retry_backoff = max(1.0, float(getattr(Config, 'YFINANCE_RETRY_BACKOFF', 1.5)))
        cooldown = int(getattr(Config, 'YFINANCE_RATE_LIMIT_COOLDOWN', 120))
        self.rate_limit_state = RateLimitState(cooldown=cooldown)
        
        # Crear directorio de caché si no existe
        if not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir)
    
    def _get_cache_key(self, ticker: str, period: str, interval: str) -> str:
        """
        Generar clave única para caché.
        
        Args:
            ticker: Símbolo de la acción
            period: Período histórico
            interval: Intervalo de tiempo
            
        Returns:
            Clave hash para caché
        """
        key_string = f"{ticker}_{period}_{interval}_v3"
        return hashlib.md5(key_string.encode()).hexdigest()
    
    def _load_from_cache(self, cache_key: str, allow_stale: bool = False) -> Optional[pd.DataFrame]:
        """
        Cargar datos desde caché (memoria y disco).
        
        Args:
            cache_key: Clave de caché
            allow_stale: Ignorar expiración de caché cuando es True
            
        Returns:
            DataFrame con datos o None si no está en caché
        """
        # Verificar caché en memoria
        if cache_key in self.in_memory_cache:
            cached_time, data = self.in_memory_cache[cache_key]
            if allow_stale or datetime.now() - cached_time < self.cache_duration:
                return self._ensure_index_name(data.copy())
        
        # Verificar caché en disco
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.pkl")
        if os.path.exists(cache_file):
            file_mtime = datetime.fromtimestamp(os.path.getmtime(cache_file))
            if allow_stale or datetime.now() - file_mtime < self.cache_duration:
                try:
                    with open(cache_file, 'rb') as f:
                        data = pickle.load(f)
                    # Actualizar caché en memoria
                    self.in_memory_cache[cache_key] = (datetime.now(), data.copy())
                    return self._ensure_index_name(data)
                except (pickle.PickleError, EOFError):
                    # Archivo corrupto, eliminar
                    os.remove(cache_file)
        
        return None
    
    def _save_to_cache(self, cache_key: str, data: pd.DataFrame):
        """
        Guardar datos en caché (memoria y disco).
        
        Args:
            cache_key: Clave de caché
            data: DataFrame a guardar
        """
        # Guardar en memoria
        self.in_memory_cache[cache_key] = (datetime.now(), self._ensure_index_name(data.copy()))
        
        # Guardar en disco
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.pkl")
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(data, f)
        except (IOError, pickle.PickleError) as e:
            print(f"Warning: Could not save to disk cache: {e}")
    
    def _download_from_yfinance(self, ticker: str, period: str, interval: str) -> pd.DataFrame:
        """
        Descargar datos manejando reintentos ante rate limits.
        """
        stock = yf.Ticker(ticker)
        wait_time = 1.0
        last_exception: Optional[Exception] = None
        attempts = max(1, self.max_retries)
        
        for attempt in range(attempts):
            if self.rate_limit_state.is_active() and attempt > 0:
                break
            try:
                return stock.history(period=period, interval=interval, raise_errors=True)
            except Exception as exc:
                last_exception = exc
                if is_rate_limit_error(exc):
                    self.rate_limit_state.mark(exc)
                if attempt == attempts - 1:
                    break
                time.sleep(wait_time)
                wait_time *= self.retry_backoff
        
        if last_exception:
            raise last_exception
        return pd.DataFrame()
    
    def validate_ticker(self, ticker: str) -> bool:
        """
        Validar que el ticker sea seguro y permitido.
        
        Args:
            ticker: Símbolo a validar
            
        Returns:
            True si es válido, False en caso contrario
        """
        # Validaciones de seguridad
        if not isinstance(ticker, str):
            return False
        
        # Solo letras, longitud razonable
        if not ticker.isalpha() or len(ticker) > 10:
            return False
        
        # Verificar en lista de tickers permitidos (configurable)
        if Config.ALLOWED_TICKERS and ticker.upper() not in Config.ALLOWED_TICKERS:
            # Podemos omitir esta validación en desarrollo
            if Config.FLASK_ENV == 'production':
                return False
        
        return True
    
    def get_stock_data(self, ticker: str, period: str = "1y", 
                      interval: str = "1d", force_refresh: bool = False) -> pd.DataFrame:
        """
        Obtener datos históricos de una acción.
        
        Args:
            ticker: Símbolo de la acción (ej: 'AAPL')
            period: Período histórico ('1d', '1mo', '1y', '5y', 'max')
            interval: Intervalo ('1d', '1h', '1m', '5m', '15m')
            force_refresh: Ignorar caché y descargar datos nuevos
            
        Returns:
            DataFrame con datos históricos
            
        Raises:
            ValueError: Si el ticker no es válido
            Exception: Si hay error en la descarga
        """
        # Validar ticker
        if not self.validate_ticker(ticker):
            raise ValueError(f"Ticker inválido o no permitido: {ticker}")
        
        ticker = ticker.upper()
        cache_key = self._get_cache_key(ticker, period, interval)
        
        rate_limited = self.rate_limit_state.is_active()
        stale_cache: Optional[pd.DataFrame] = None
        
        # Verificar caché si no se fuerza refresh
        if not force_refresh:
            cached_data = self._load_from_cache(cache_key)
            if cached_data is not None:
                return cached_data.copy()
        
        # En caso de rate limit reciente, intentar usar caché obsoleto o muestras
        if rate_limited and not force_refresh:
            stale_cache = self._load_from_cache(cache_key, allow_stale=True)
            if stale_cache is not None:
                return stale_cache.copy()
            if self.allow_sample_data:
                sample_df = self._generate_sample_data(ticker, period, interval)
                self._save_to_cache(cache_key, sample_df)
                return sample_df.copy()
            raise RuntimeError("Temporalmente limitado por Yahoo Finance. Intenta de nuevo más tarde.")
        
        try:
            # Descargar datos usando yfinance con reintentos
            df = self._download_from_yfinance(ticker, period, interval)
            
            if df.empty:
                raise ValueError(f"No se encontraron datos para {ticker}")
            
            # Limpieza básica (como en notebooks Unidad 1)
            df = self._clean_dataframe(df)
            
            # Calcular métricas adicionales
            df = self._calculate_metrics(df)
            df.attrs['source'] = 'yfinance'
            
            # Guardar en caché
            self._save_to_cache(cache_key, df)
            
            return df.copy()
            
        except Exception as e:
            error_msg = f"Error descargando datos para {ticker}: {str(e)}"
            print(error_msg)
            
            if is_rate_limit_error(e):
                stale_cache = stale_cache or self._load_from_cache(cache_key, allow_stale=True)
                if stale_cache is not None:
                    return stale_cache.copy()
            
            if self.allow_sample_data:
                sample_df = self._generate_sample_data(ticker, period, interval)
                self._save_to_cache(cache_key, sample_df)
                return sample_df.copy()
            
            raise
    
    def _clean_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Limpiar y preparar DataFrame.
        
        Args:
            df: DataFrame original de yfinance
            
        Returns:
            DataFrame limpio
        """
        # Hacer una copia para no modificar el original
        df_clean = df.copy()
        
        # Eliminar filas con NaN en columnas críticas
        df_clean = df_clean.dropna(subset=['Close', 'Volume'])
        
        # Asegurar que el índice es datetime
        if not isinstance(df_clean.index, pd.DatetimeIndex):
            df_clean.index = pd.to_datetime(df_clean.index)
        
        # Ordenar por fecha (ascendente)
        df_clean = df_clean.sort_index()
        df_clean.index.name = 'Date'
        
        return df_clean
    
    def _calculate_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calcular métricas financieras básicas.
        
        Args:
            df: DataFrame con datos de precios
            
        Returns:
            DataFrame con métricas adicionales
        """
        df = df.copy()
        
        # Returns simples
        df['Returns'] = df['Close'].pct_change()
        df['Returns'] = df['Returns'].replace([np.inf, -np.inf], np.nan).fillna(0)
        
        # Returns logarítmicos
        df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))
        df['Log_Returns'] = df['Log_Returns'].replace([np.inf, -np.inf], np.nan).fillna(0)
        
        # Volatilidad (rolling 20 días)
        df['Volatility_20d'] = df['Returns'].rolling(window=20).std() * np.sqrt(252)
        df['Volatility_20d'] = df['Volatility_20d'].replace([np.inf, -np.inf], np.nan)
        
        # Volumen promedio (rolling 20 días)
        df['Volume_MA_20d'] = df['Volume'].rolling(window=20).mean()
        
        # Precio promedio
        df['Typical_Price'] = (df['High'] + df['Low'] + df['Close']) / 3
        
        return df
    
    def get_multiple_stocks(self, tickers: List[str], period: str = "1y", 
                           interval: str = "1d") -> Dict[str, pd.DataFrame]:
        """
        Obtener datos para múltiples tickers.
        
        Args:
            tickers: Lista de símbolos
            period: Período histórico
            interval: Intervalo
            
        Returns:
            Diccionario con DataFrames por ticker
        """
        results = {}
        
        for ticker in tickers[:10]:  # Limitar a 10 tickers por request
            if self.validate_ticker(ticker):
                try:
                    df = self.get_stock_data(ticker, period, interval)
                    results[ticker] = df
                except Exception as e:
                    print(f"Error obteniendo {ticker}: {e}")
                    results[ticker] = None
        
        return results
    
    def get_stock_info(self, ticker: str) -> Dict:
        """
        Obtener información general de una acción.
        
        Args:
            ticker: Símbolo de la acción
            
        Returns:
            Diccionario con información
        """
        if not self.validate_ticker(ticker):
            return {"error": "Ticker inválido"}
        
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            
            # Extraer información relevante
            relevant_info = {
                'symbol': ticker.upper(),
                'name': info.get('longName', ''),
                'sector': info.get('sector', ''),
                'industry': info.get('industry', ''),
                'market_cap': info.get('marketCap'),
                'current_price': info.get('currentPrice'),
                'pe_ratio': info.get('trailingPE'),
                'dividend_yield': info.get('dividendYield'),
                '52_week_high': info.get('fiftyTwoWeekHigh'),
                '52_week_low': info.get('fiftyTwoWeekLow'),
                'avg_volume': info.get('averageVolume'),
                'currency': info.get('currency', 'USD')
            }
            
            return relevant_info
            
        except Exception as e:
            if is_rate_limit_error(e):
                self.rate_limit_state.mark(e)
                return {
                    "error": "rate_limited",
                    "message": "Temporalmente sin datos en vivo por límite de Yahoo Finance",
                    "ticker": ticker
                }
            return {"error": str(e), "ticker": ticker}
    
    def _period_to_days(self, period: str) -> int:
        """
        Convertir el parámetro period de yfinance a días aproximados.
        """
        mapping = {
            '1d': 1, '5d': 5, '1wk': 7, '1mo': 30, '3mo': 90, '6mo': 180,
            '1y': 365, '2y': 730, '5y': 1825, '10y': 3650, 'ytd': 365,
            'max': 3650
        }
        if period in mapping:
            return mapping[period]
        if period.endswith('mo'):
            try:
                return int(period[:-2]) * 30
            except ValueError:
                return 365
        if period.endswith('y'):
            try:
                return int(period[:-1]) * 365
            except ValueError:
                return 365
        return 365
    
    def _generate_sample_data(self, ticker: str, period: str, interval: str) -> pd.DataFrame:
        """
        Generar un DataFrame sintético para modo offline/demo.
        """
        days = self._period_to_days(period)
        max_points = 1825  # ~5 años de datos diarios
        periods = max(60, min(max_points, days))
        dates = pd.date_range(end=datetime.now(), periods=periods, freq='D')
        
        seed = int(hashlib.sha256(ticker.encode()).hexdigest(), 16) % (2**32)
        rng = np.random.default_rng(seed)
        
        base_price = 40 + (seed % 200)
        noise = rng.normal(0, 0.01, size=periods)
        close = base_price * np.cumprod(1 + noise)
        open_price = close * (1 + rng.normal(0, 0.002, size=periods))
        high = np.maximum(open_price, close) * (1 + rng.uniform(0.001, 0.02, size=periods))
        low = np.minimum(open_price, close) * (1 - rng.uniform(0.001, 0.02, size=periods))
        volume = rng.integers(800_000, 6_000_000, size=periods)
        
        df = pd.DataFrame({
            'Open': open_price,
            'High': high,
            'Low': low,
            'Close': close,
            'Adj Close': close,
            'Volume': volume
        }, index=dates)
        
        df = self._clean_dataframe(df)
        df = self._calculate_metrics(df)
        df.attrs['source'] = 'sample'
        return df

    def _ensure_index_name(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Garantizar que el índice tenga nombre 'Date' para serialización consistente.
        """
        if df.index.name != 'Date':
            df.index.name = 'Date'
        return df
    
    def export_to_csv(self, ticker: str, period: str = "1y", 
                     filename: str = None) -> str:
        """
        Exportar datos a CSV (para compatibilidad con notebooks).
        
        Args:
            ticker: Símbolo de la acción
            period: Período histórico
            filename: Nombre del archivo (opcional)
            
        Returns:
            Ruta del archivo CSV
        """
        df = self.get_stock_data(ticker, period)
        
        if filename is None:
            filename = f"{ticker}_{period}_{datetime.now().strftime('%Y%m%d')}.csv"
        
        # Asegurar que es un archivo seguro
        if not filename.endswith('.csv'):
            filename += '.csv'
        
        # Crear directorio de exportación si no existe
        export_dir = os.path.join(Config.BASE_DIR, 'exports')
        if not os.path.exists(export_dir):
            os.makedirs(export_dir)
        
        filepath = os.path.join(export_dir, filename)
        df.to_csv(filepath)
        
        return filepath
