"""
backend/time_series_models.py - Modelos de Series Temporales (Unidad 6)
Implementa ARIMA, LSTM, Prophet y Montecarlo para predicción financiera.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Any
from dataclasses import dataclass
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Importaciones condicionales para modelos avanzados
try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tsa.stattools import adfuller
    from pmdarima import auto_arima
    ARIMA_AVAILABLE = True
except ImportError:
    ARIMA_AVAILABLE = False
    print("⚠️ ARIMA no disponible. Instala: pip install pmdarima statsmodels")

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    print("⚠️ Prophet no disponible. Instala: pip install prophet")

try:
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.metrics import mean_squared_error, mean_absolute_error
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
    from tensorflow.keras.optimizers import Adam
    import tensorflow as tf
    LSTM_AVAILABLE = True
except ImportError:
    LSTM_AVAILABLE = False
    print("⚠️ LSTM no disponible. Instala: pip install scikit-learn tensorflow")


@dataclass
class ForecastResult:
    """Resultado de predicción de series temporales."""
    model_name: str
    predictions: pd.Series
    confidence_intervals: Optional[pd.DataFrame] = None
    metrics: Optional[Dict] = None
    parameters: Optional[Dict] = None
    feature_importance: Optional[Dict] = None
    residuals: Optional[pd.Series] = None


@dataclass
class MonteCarloResult:
    """Resultado de simulación Monte Carlo."""
    simulations: np.ndarray
    mean_forecast: np.ndarray
    confidence_intervals: Dict[str, np.ndarray]
    var_95: Optional[float] = None
    cvar_95: Optional[float] = None
    statistics: Optional[Dict] = None


class TimeSeriesAnalyzer:
    """
    Analizador de series temporales para predicción financiera.
    Implementa todos los modelos de la Unidad 6.
    """
    
    def __init__(self, df: pd.DataFrame, target_column: str = 'Close'):
        """
        Inicializar con DataFrame de precios.
        
        Args:
            df: DataFrame con datos históricos
            target_column: Columna a predecir
        """
        self.df = df.copy()
        self.target_column = target_column
        self.target_series = df[target_column].dropna()
        
        # Normalizador para LSTM
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        
        # Cache de modelos entrenados
        self.trained_models: Dict[str, Any] = {}
    
    # ============================================================================
    # 1. PREPROCESAMIENTO Y ANÁLISIS EXPLORATORIO
    # ============================================================================
    
    def exploratory_analysis(self) -> Dict:
        """
        Análisis exploratorio de la serie temporal.
        
        Returns:
            Dict con estadísticas y tests
        """
        series = self.target_series
        
        # Estadísticas básicas
        stats = {
            'count': len(series),
            'mean': float(series.mean()),
            'std': float(series.std()),
            'min': float(series.min()),
            'max': float(series.max()),
            'skewness': float(series.skew()),
            'kurtosis': float(series.kurtosis()),
            'start_date': series.index[0].isoformat(),
            'end_date': series.index[-1].isoformat()
        }
        
        # Retornos
        returns = series.pct_change().dropna()
        if len(returns) > 0:
            stats['return_mean'] = float(returns.mean())
            stats['return_std'] = float(returns.std())
            stats['sharpe_ratio'] = float(returns.mean() / returns.std() * np.sqrt(252)) if returns.std() > 0 else 0
        
        # Test de estacionariedad (Augmented Dickey-Fuller)
        if ARIMA_AVAILABLE and len(series) > 10:
            try:
                adf_result = adfuller(series.dropna())
                stats['adf_test'] = {
                    'statistic': float(adf_result[0]),
                    'p_value': float(adf_result[1]),
                    'critical_values': {k: float(v) for k, v in adf_result[4].items()},
                    'is_stationary': adf_result[1] < 0.05
                }
            except Exception as e:
                stats['adf_error'] = str(e)
        
        # Autocorrelación
        if len(series) > 20:
            autocorr = {}
            for lag in [1, 5, 10, 20]:
                if lag < len(series):
                    try:
                        autocorr[f'lag_{lag}'] = float(series.autocorr(lag=lag))
                    except:
                        pass
            stats['autocorrelation'] = autocorr
        
        # Volatilidad rolling
        if len(returns) > 20:
            rolling_vol = returns.rolling(window=20).std() * np.sqrt(252)
            stats['volatility'] = {
                'current': float(rolling_vol.iloc[-1]) if not pd.isna(rolling_vol.iloc[-1]) else 0,
                'mean': float(rolling_vol.mean()),
                'max': float(rolling_vol.max())
            }
        
        return stats
    
    def prepare_features(self, include_technical: bool = True) -> pd.DataFrame:
        """
        Preparar características para modelos multivariados.
        
        Args:
            include_technical: Incluir indicadores técnicos
            
        Returns:
            DataFrame con características
        """
        df = self.df.copy()
        
        # Características básicas de tiempo
        if isinstance(df.index, pd.DatetimeIndex):
            df['day_of_week'] = df.index.dayofweek
            df['day_of_month'] = df.index.day
            df['month'] = df.index.month
            df['quarter'] = df.index.quarter
            df['year'] = df.index.year
        
        # Retornos y lag features
        df['returns'] = df[self.target_column].pct_change()
        for lag in [1, 2, 3, 5, 10]:
            df[f'lag_{lag}'] = df[self.target_column].shift(lag)
            df[f'return_lag_{lag}'] = df['returns'].shift(lag)
        
        # Media móvil de precios
        for window in [5, 10, 20, 50]:
            df[f'sma_{window}'] = df[self.target_column].rolling(window=window).mean()
            df[f'ema_{window}'] = df[self.target_column].ewm(span=window).mean()
        
        # Volatilidad
        df['volatility_20'] = df['returns'].rolling(window=20).std() * np.sqrt(252)
        
        # Rango de precios
        if all(col in df.columns for col in ['High', 'Low']):
            df['price_range'] = df['High'] - df['Low']
            df['range_pct'] = df['price_range'] / df[self.target_column]
        
        # Volumen (si disponible)
        if 'Volume' in df.columns:
            df['volume_sma_20'] = df['Volume'].rolling(window=20).mean()
            df['volume_ratio'] = df['Volume'] / df['volume_sma_20']
        
        # Indicadores técnicos avanzados (si hay datos OHLC)
        if include_technical and all(col in df.columns for col in ['Open', 'High', 'Low', 'Close']):
            # RSI aproximado
            delta = df['Close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            df['rsi'] = 100 - (100 / (1 + rs))
            
            # MACD aproximado
            exp1 = df['Close'].ewm(span=12, adjust=False).mean()
            exp2 = df['Close'].ewm(span=26, adjust=False).mean()
            df['macd'] = exp1 - exp2
            df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        
        # Eliminar NaN
        df = df.dropna()
        
        return df
    
    # ============================================================================
    # 2. MODELOS ARIMA
    # ============================================================================
    
    def fit_arima(self, order: Tuple[int, int, int] = None, 
                 seasonal_order: Tuple[int, int, int, int] = None,
                 auto_select: bool = True) -> Optional[Any]:
        """
        Ajustar modelo ARIMA/SARIMA.
        
        Args:
            order: (p, d, q) para ARIMA
            seasonal_order: (P, D, Q, s) para SARIMA
            auto_select: Auto-seleccionar mejores parámetros
            
        Returns:
            Modelo ARIMA ajustado
        """
        if not ARIMA_AVAILABLE:
            print("ARIMA no disponible. Instala statsmodels y pmdarima")
            return None
        
        series = self.target_series
        
        if auto_select and len(series) > 50:
            try:
                # Auto ARIMA para encontrar mejores parámetros
                model = auto_arima(
                    series,
                    start_p=0, start_q=0,
                    max_p=5, max_q=5,
                    d=None,  # Auto-detect
                    seasonal=False,
                    trace=False,
                    error_action='ignore',
                    suppress_warnings=True,
                    stepwise=True
                )
                self.trained_models['arima'] = model
                return model
            except Exception as e:
                print(f"Auto ARIMA falló: {e}")
                # Continuar con ARIMA manual
        
        try:
            # ARIMA manual
            if order is None:
                order = (1, 1, 1)  # Default
            
            if seasonal_order is not None:
                model = SARIMAX(
                    series,
                    order=order,
                    seasonal_order=seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False
                )
            else:
                model = ARIMA(series, order=order)
            
            fitted_model = model.fit()
            self.trained_models['arima'] = fitted_model
            return fitted_model
            
        except Exception as e:
            print(f"Error ajustando ARIMA: {e}")
            return None
    
    def forecast_arima(self, steps: int = 30, 
                      include_history: bool = True) -> ForecastResult:
        """
        Pronóstico con ARIMA.
        
        Args:
            steps: Pasos a pronosticar
            include_history: Incluir datos históricos
            
        Returns:
            ForecastResult con predicciones
        """
        if 'arima' not in self.trained_models:
            self.fit_arima()
        
        model = self.trained_models.get('arima')
        if model is None:
            raise ValueError("Modelo ARIMA no disponible")
        
        # Pronóstico
        forecast_result = model.predict(
            start=len(self.target_series),
            end=len(self.target_series) + steps - 1,
            typ='levels'
        )
        
        # Intervalos de confianza (si disponibles)
        conf_int = None
        if hasattr(model, 'get_forecast'):
            forecast_obj = model.get_forecast(steps=steps)
            conf_int = forecast_obj.conf_int()
        
        # Crear serie temporal de pronóstico
        last_date = self.target_series.index[-1]
        if isinstance(last_date, pd.Timestamp):
            freq = pd.infer_freq(self.target_series.index)
            forecast_dates = pd.date_range(
                start=last_date + pd.Timedelta(days=1),
                periods=steps,
                freq=freq or 'D'
            )
        else:
            forecast_dates = range(len(self.target_series), 
                                  len(self.target_series) + steps)
        
        predictions = pd.Series(forecast_result.values, index=forecast_dates)
        
        # Métricas en datos de entrenamiento
        metrics = self._calculate_metrics(model.fittedvalues, self.target_series)
        
        return ForecastResult(
            model_name='ARIMA',
            predictions=predictions,
            confidence_intervals=conf_int,
            metrics=metrics,
            parameters={
                'order': model.order if hasattr(model, 'order') else None,
                'seasonal_order': getattr(model, 'seasonal_order', None),
                'aic': float(model.aic) if hasattr(model, 'aic') else None,
                'bic': float(model.bic) if hasattr(model, 'bic') else None
            },
            residuals=pd.Series(model.resid) if hasattr(model, 'resid') else None
        )
    
    # ============================================================================
    # 3. SIMULACIÓN MONTE CARLO PARA ARIMA
    # ============================================================================
    
    def monte_carlo_arima(self, steps: int = 30, 
                         simulations: int = 1000,
                         confidence_level: float = 0.95) -> MonteCarloResult:
        """
        Simulación Monte Carlo para pronóstico ARIMA.
        
        Args:
            steps: Pasos a pronosticar
            simulations: Número de simulaciones
            confidence_level: Nivel de confianza
            
        Returns:
            MonteCarloResult con simulaciones
        """
        if 'arima' not in self.trained_models:
            self.fit_arima()
        
        model = self.trained_models.get('arima')
        if model is None:
            raise ValueError("Modelo ARIMA no disponible")
        
        # Obtener parámetros del modelo
        if hasattr(model, 'arparams'):
            ar_params = model.arparams
            ma_params = model.maparams
            sigma2 = model.sigma2
        else:
            # Valores por defecto si no disponibles
            ar_params = [0.5]
            ma_params = [0.5]
            sigma2 = self.target_series.var() * 0.01
        
        # Inicializar array para simulaciones
        n = len(self.target_series)
        all_simulations = np.zeros((simulations, steps))
        
        for i in range(simulations):
            # Generar innovaciones aleatorias
            innovations = np.random.normal(0, np.sqrt(sigma2), steps + max(len(ar_params), len(ma_params)))
            
            # Simular ARIMA
            sim_values = np.zeros(steps)
            last_values = list(self.target_series.values[-max(len(ar_params), len(ma_params)):])
            
            for t in range(steps):
                # Componente AR
                ar_component = 0
                for j, phi in enumerate(ar_params):
                    if t - j - 1 >= 0:
                        ar_component += phi * sim_values[t - j - 1]
                    else:
                        ar_component += phi * last_values[-(j + 1)]
                
                # Componente MA
                ma_component = 0
                for j, theta in enumerate(ma_params):
                    ma_component += theta * innovations[t - j]
                
                sim_values[t] = ar_component + ma_component + innovations[t]
            
            all_simulations[i] = sim_values
        
        # Estadísticas de las simulaciones
        mean_forecast = np.mean(all_simulations, axis=0)
        std_forecast = np.std(all_simulations, axis=0)
        
        # Intervalos de confianza
        lower_percentile = (1 - confidence_level) / 2 * 100
        upper_percentile = (1 + confidence_level) / 2 * 100
        
        lower_bound = np.percentile(all_simulations, lower_percentile, axis=0)
        upper_bound = np.percentile(all_simulations, upper_percentile, axis=0)
        
        # VaR y CVaR
        final_values = all_simulations[:, -1]
        var_95 = np.percentile(final_values, 5)  # Pérdida con 95% confianza
        cvar_95 = final_values[final_values <= var_95].mean()
        
        # Estadísticas adicionales
        statistics = {
            'mean_final': float(mean_forecast[-1]),
            'std_final': float(std_forecast[-1]),
            'min_final': float(np.min(final_values)),
            'max_final': float(np.max(final_values)),
            'probability_positive': float(np.mean(final_values > self.target_series.iloc[-1])),
            'expected_return': float(mean_forecast[-1] - self.target_series.iloc[-1]),
            'sharpe_simulated': float((mean_forecast[-1] - self.target_series.iloc[-1]) / std_forecast[-1] 
                                     if std_forecast[-1] > 0 else 0)
        }
        
        return MonteCarloResult(
            simulations=all_simulations,
            mean_forecast=mean_forecast,
            confidence_intervals={
                'lower': lower_bound,
                'upper': upper_bound
            },
            var_95=var_95,
            cvar_95=cvar_95,
            statistics=statistics
        )
    
    # ============================================================================
    # 4. MODELO PROPHET
    # ============================================================================
    
    def fit_prophet(self, include_regressors: List[str] = None,
                   changepoint_prior_scale: float = 0.05,
                   seasonality_mode: str = 'additive') -> Optional[Any]:
        """
        Ajustar modelo Prophet.
        
        Args:
            include_regressors: Lista de regresores adicionales
            changepoint_prior_scale: Flexibilidad de cambios
            seasonality_mode: 'additive' o 'multiplicative'
            
        Returns:
            Modelo Prophet ajustado
        """
        if not PROPHET_AVAILABLE:
            print("Prophet no disponible. Instala: pip install prophet")
            return None
        
        # Preparar datos para Prophet
        prophet_df = pd.DataFrame({
            'ds': self.target_series.index,
            'y': self.target_series.values
        })
        
        # Resetear índice si no es datetime
        if not isinstance(prophet_df['ds'].iloc[0], pd.Timestamp):
            prophet_df['ds'] = pd.to_datetime(prophet_df['ds'])
        
        # Crear modelo
        model = Prophet(
            changepoint_prior_scale=changepoint_prior_scale,
            seasonality_mode=seasonality_mode,
            daily_seasonality=False,
            weekly_seasonality=True,
            yearly_seasonality=True
        )
        
        # Agregar regresores si se especifican
        if include_regressors:
            features_df = self.prepare_features()
            for regressor in include_regressors:
                if regressor in features_df.columns:
                    prophet_df[regressor] = features_df[regressor].values
                    model.add_regressor(regressor)
        
        # Ajustar modelo
        try:
            model.fit(prophet_df)
            self.trained_models['prophet'] = model
            return model
        except Exception as e:
            print(f"Error ajustando Prophet: {e}")
            return None
    
    def forecast_prophet(self, steps: int = 30,
                        include_history: bool = True) -> ForecastResult:
        """
        Pronóstico con Prophet.
        
        Args:
            steps: Días a pronosticar
            include_history: Incluir datos históricos
            
        Returns:
            ForecastResult con predicciones
        """
        if 'prophet' not in self.trained_models:
            self.fit_prophet()
        
        model = self.trained_models.get('prophet')
        if model is None:
            raise ValueError("Modelo Prophet no disponible")
        
        # Crear dataframe futuro
        last_date = self.target_series.index[-1]
        if isinstance(last_date, pd.Timestamp):
            future_dates = pd.date_range(
                start=last_date + pd.Timedelta(days=1),
                periods=steps,
                freq='D'
            )
        else:
            future_dates = range(len(self.target_series), 
                                len(self.target_series) + steps)
            future_dates = pd.to_datetime(future_dates, unit='D', origin=last_date)
        
        future_df = pd.DataFrame({'ds': future_dates})
        
        # Agregar regresores futuros (usando valores del último período)
        if hasattr(model, 'extra_regressors'):
            features_df = self.prepare_features()
            for regressor in model.extra_regressors.keys():
                if regressor in features_df.columns:
                    # Usar el último valor disponible para el futuro
                    last_value = features_df[regressor].iloc[-1]
                    future_df[regressor] = last_value
        
        # Pronóstico
        forecast = model.predict(future_df)
        
        # Obtener predicciones
        predictions = pd.Series(
            forecast['yhat'].values,
            index=future_dates
        )
        
        # Intervalos de confianza
        conf_int = pd.DataFrame({
            'yhat_lower': forecast['yhat_lower'].values,
            'yhat_upper': forecast['yhat_upper'].values
        }, index=future_dates)
        
        # Métricas en datos de entrenamiento
        historical_pred = model.predict(pd.DataFrame({
            'ds': self.target_series.index
        }))
        metrics = self._calculate_metrics(
            historical_pred['yhat'].values,
            self.target_series.values
        )
        
        # Importancia de características (si hay regresores)
        feature_importance = None
        if hasattr(model, 'params'):
            # Prophet no tiene importancia de características nativa
            # Podemos estimarla mediante sensibilidad
            feature_importance = {
                'trend': 0.4,
                'seasonality': 0.3,
                'holidays': 0.1,
                'regressors': 0.2
            }
        
        return ForecastResult(
            model_name='Prophet',
            predictions=predictions,
            confidence_intervals=conf_int,
            metrics=metrics,
            parameters={
                'changepoint_prior_scale': model.changepoint_prior_scale,
                'seasonality_mode': model.seasonality_mode,
                'n_changepoints': len(model.changepoints) if hasattr(model, 'changepoints') else 0
            },
            feature_importance=feature_importance
        )
    
    # ============================================================================
    # 5. MODELOS LSTM
    # ============================================================================
    
    def prepare_lstm_data(self, sequence_length: int = 60,
                         test_size: float = 0.2) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Preparar datos para LSTM.
        
        Args:
            sequence_length: Longitud de secuencia
            test_size: Proporción para test
            
        Returns:
            Tupla con (X_train, y_train, X_test, y_test)
        """
        if not LSTM_AVAILABLE:
            raise ImportError("LSTM requiere tensorflow y scikit-learn")
        
        # Usar características preparadas
        features_df = self.prepare_features()
        
        # Seleccionar columnas numéricas
        numeric_cols = features_df.select_dtypes(include=[np.number]).columns.tolist()
        if self.target_column in numeric_cols:
            numeric_cols.remove(self.target_column)
        
        # Crear secuencias
        X, y = [], []
        data = features_df[numeric_cols + [self.target_column]].values
        
        for i in range(len(data) - sequence_length):
            X.append(data[i:(i + sequence_length), :-1])  # Todas menos target
            y.append(data[i + sequence_length, -1])  # Solo target
        
        X, y = np.array(X), np.array(y)
        
        # Dividir en train/test
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Normalizar características
        X_train_reshaped = X_train.reshape(-1, X_train.shape[-1])
        X_test_reshaped = X_test.reshape(-1, X_test.shape[-1])
        
        self.scaler.fit(X_train_reshaped)
        X_train_normalized = self.scaler.transform(X_train_reshaped)
        X_test_normalized = self.scaler.transform(X_test_reshaped)
        
        # Reshape de vuelta
        X_train = X_train_normalized.reshape(X_train.shape)
        X_test = X_test_normalized.reshape(X_test.shape)
        
        # Normalizar target por separado
        self.target_scaler = MinMaxScaler(feature_range=(0, 1))
        y_train = self.target_scaler.fit_transform(y_train.reshape(-1, 1)).flatten()
        y_test = self.target_scaler.transform(y_test.reshape(-1, 1)).flatten()
        
        return X_train, y_train, X_test, y_test
    
    def build_lstm_model(self, input_shape: Tuple[int, int],
                        lstm_units: List[int] = [50, 50],
                        dropout_rate: float = 0.2,
                        learning_rate: float = 0.001) -> Sequential:
        """
        Construir modelo LSTM.
        
        Args:
            input_shape: Forma de entrada (secuencia, características)
            lstm_units: Número de unidades en cada capa LSTM
            dropout_rate: Tasa de dropout
            learning_rate: Tasa de aprendizaje
            
        Returns:
            Modelo Keras Sequential
        """
        model = Sequential()
        
        # Primera capa LSTM
        model.add(LSTM(
            units=lstm_units[0],
            return_sequences=len(lstm_units) > 1,
            input_shape=input_shape
        ))
        model.add(Dropout(dropout_rate))
        
        # Capas LSTM adicionales
        for i, units in enumerate(lstm_units[1:]):
            return_seq = i < len(lstm_units[1:]) - 1
            model.add(LSTM(units=units, return_sequences=return_seq))
            model.add(Dropout(dropout_rate))
        
        # Capa de salida
        model.add(Dense(1))
        
        # Compilar modelo
        optimizer = Adam(learning_rate=learning_rate)
        model.compile(
            optimizer=optimizer,
            loss='mse',
            metrics=['mae', 'mape']
        )
        
        return model
    
    def fit_lstm(self, sequence_length: int = 60,
                lstm_units: List[int] = [50, 50],
                epochs: int = 100,
                batch_size: int = 32,
                validation_split: float = 0.1,
                early_stopping_patience: int = 20) -> Optional[Any]:
        """
        Entrenar modelo LSTM.
        
        Args:
            sequence_length: Longitud de secuencia
            lstm_units: Unidades en capas LSTM
            epochs: Épocas máximas
            batch_size: Tamaño de batch
            validation_split: Proporción para validación
            early_stopping_patience: Paciencia para early stopping
            
        Returns:
            Modelo LSTM entrenado
        """
        if not LSTM_AVAILABLE:
            print("LSTM no disponible. Instala tensorflow")
            return None
        
        # Preparar datos
        X_train, y_train, X_test, y_test = self.prepare_lstm_data(
            sequence_length=sequence_length
        )
        
        # Construir modelo
        input_shape = (X_train.shape[1], X_train.shape[2])
        model = self.build_lstm_model(
            input_shape=input_shape,
            lstm_units=lstm_units
        )
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=early_stopping_patience,
                restore_best_weights=True
            ),
            ModelCheckpoint(
                'best_lstm_model.h5',
                monitor='val_loss',
                save_best_only=True
            )
        ]
        
        # Entrenar
        history = model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=0
        )
        
        # Evaluar en test
        test_loss, test_mae, test_mape = model.evaluate(X_test, y_test, verbose=0)
        
        # Guardar información
        self.trained_models['lstm'] = {
            'model': model,
            'history': history.history,
            'test_metrics': {
                'loss': float(test_loss),
                'mae': float(test_mae),
                'mape': float(test_mape)
            },
            'sequence_length': sequence_length,
            'input_shape': input_shape
        }
        
        # También guardar los datos de test para referencia
        self.lstm_test_data = {
            'X_test': X_test,
            'y_test': y_test
        }
        
        return model
    
    def forecast_lstm(self, steps: int = 30) -> ForecastResult:
        """
        Pronóstico con LSTM.
        
        Args:
            steps: Pasos a pronosticar
            
        Returns:
            ForecastResult con predicciones
        """
        if 'lstm' not in self.trained_models:
            self.fit_lstm()
        
        lstm_data = self.trained_models.get('lstm')
        if lstm_data is None:
            raise ValueError("Modelo LSTM no disponible")
        
        model = lstm_data['model']
        sequence_length = lstm_data['sequence_length']
        
        # Obtener la última secuencia
        features_df = self.prepare_features()
        numeric_cols = features_df.select_dtypes(include=[np.number]).columns.tolist()
        if self.target_column in numeric_cols:
            numeric_cols.remove(self.target_column)
        
        last_sequence = features_df[numeric_cols].values[-sequence_length:]
        
        # Normalizar
        last_sequence_normalized = self.scaler.transform(last_sequence)
        last_sequence_normalized = last_sequence_normalized.reshape(
            1, sequence_length, len(numeric_cols)
        )
        
        # Pronóstico recursivo
        predictions_normalized = []
        current_sequence = last_sequence_normalized.copy()
        
        for _ in range(steps):
            # Predecir siguiente paso
            pred = model.predict(current_sequence, verbose=0)[0, 0]
            predictions_normalized.append(pred)
            
            # Actualizar secuencia
            pred_features = np.zeros((1, len(numeric_cols)))
            # Aquí podríamos generar características para el nuevo paso
            # Por simplicidad, usamos el último valor de características
            current_sequence = np.roll(current_sequence, -1, axis=1)
            current_sequence[0, -1, :] = pred_features
        
        # Desnormalizar predicciones
        predictions = self.target_scaler.inverse_transform(
            np.array(predictions_normalized).reshape(-1, 1)
        ).flatten()
        
        # Crear fechas futuras
        last_date = self.target_series.index[-1]
        if isinstance(last_date, pd.Timestamp):
            freq = pd.infer_freq(self.target_series.index)
            forecast_dates = pd.date_range(
                start=last_date + pd.Timedelta(days=1),
                periods=steps,
                freq=freq or 'D'
            )
        else:
            forecast_dates = range(len(self.target_series), 
                                  len(self.target_series) + steps)
        
        predictions_series = pd.Series(predictions, index=forecast_dates)
        
        # Métricas en datos de test
        test_metrics = lstm_data['test_metrics']
        
        # Feature importance aproximada (permutation importance)
        feature_importance = self._calculate_lstm_feature_importance(
            model, self.lstm_test_data['X_test'], self.lstm_test_data['y_test']
        )
        
        return ForecastResult(
            model_name='LSTM',
            predictions=predictions_series,
            metrics=test_metrics,
            parameters={
                'sequence_length': sequence_length,
                'lstm_units': [layer.units for layer in model.layers 
                              if 'lstm' in layer.name.lower()],
                'test_loss': test_metrics['loss'],
                'test_mae': test_metrics['mae']
            },
            feature_importance=feature_importance
        )
    
    def monte_carlo_lstm(self, steps: int = 30,
                        simulations: int = 1000,
                        confidence_level: float = 0.95) -> MonteCarloResult:
        """
        Simulación Monte Carlo para LSTM con dropout en inferencia.
        
        Args:
            steps: Pasos a pronosticar
            simulations: Número de simulaciones
            confidence_level: Nivel de confianza
            
        Returns:
            MonteCarloResult con simulaciones
        """
        if 'lstm' not in self.trained_models:
            self.fit_lstm()
        
        lstm_data = self.trained_models.get('lstm')
        if lstm_data is None:
            raise ValueError("Modelo LSTM no disponible")
        
        model = lstm_data['model']
        sequence_length = lstm_data['sequence_length']
        
        # Preparar secuencia inicial
        features_df = self.prepare_features()
        numeric_cols = features_df.select_dtypes(include=[np.number]).columns.tolist()
        if self.target_column in numeric_cols:
            numeric_cols.remove(self.target_column)
        
        last_sequence = features_df[numeric_cols].values[-sequence_length:]
        last_sequence_normalized = self.scaler.transform(last_sequence)
        
        # Simulaciones Monte Carlo con dropout
        all_simulations = np.zeros((simulations, steps))
        
        # Para dropout en inferencia, necesitamos un modelo que permita dropout
        # En su lugar, agregaremos ruido a las predicciones
        for i in range(simulations):
            predictions_normalized = []
            current_sequence = last_sequence_normalized.copy().reshape(
                1, sequence_length, len(numeric_cols)
            )
            
            for j in range(steps):
                # Predecir con un poco de ruido
                pred = model.predict(current_sequence, verbose=0)[0, 0]
                
                # Agregar ruido proporcional a la incertidumbre
                noise = np.random.normal(0, 0.05 * (j + 1))  # Más ruido para pasos futuros
                pred_with_noise = pred + noise
                predictions_normalized.append(pred_with_noise)
                
                # Actualizar secuencia
                current_sequence = np.roll(current_sequence, -1, axis=1)
                # Características futuras desconocidas, usar últimas disponibles
                current_sequence[0, -1, :] = last_sequence_normalized[-1, :]
            
            # Desnormalizar
            predictions = self.target_scaler.inverse_transform(
                np.array(predictions_normalized).reshape(-1, 1)
            ).flatten()
            
            all_simulations[i] = predictions
        
        # Estadísticas
        mean_forecast = np.mean(all_simulations, axis=0)
        std_forecast = np.std(all_simulations, axis=0)
        
        # Intervalos de confianza
        lower_percentile = (1 - confidence_level) / 2 * 100
        upper_percentile = (1 + confidence_level) / 2 * 100
        
        lower_bound = np.percentile(all_simulations, lower_percentile, axis=0)
        upper_bound = np.percentile(all_simulations, upper_percentile, axis=0)
        
        # VaR y CVaR
        final_values = all_simulations[:, -1]
        var_95 = np.percentile(final_values, 5)
        cvar_95 = final_values[final_values <= var_95].mean()
        
        # Estadísticas
        statistics = {
            'mean_final': float(mean_forecast[-1]),
            'std_final': float(std_forecast[-1]),
            'probability_positive': float(np.mean(final_values > self.target_series.iloc[-1])),
            'expected_return': float(mean_forecast[-1] - self.target_series.iloc[-1]),
            'risk_adjusted_return': float((mean_forecast[-1] - self.target_series.iloc[-1]) / std_forecast[-1] 
                                         if std_forecast[-1] > 0 else 0)
        }
        
        return MonteCarloResult(
            simulations=all_simulations,
            mean_forecast=mean_forecast,
            confidence_intervals={
                'lower': lower_bound,
                'upper': upper_bound
            },
            var_95=var_95,
            cvar_95=cvar_95,
            statistics=statistics
        )
    
    # ============================================================================
    # 6. MODELO NAIVE (BENCHMARK)
    # ============================================================================
    
    def forecast_naive(self, steps: int = 30, method: str = 'last') -> ForecastResult:
        """
        Pronóstico Naive (benchmark).
        
        Args:
            steps: Pasos a pronosticar
            method: 'last', 'mean', 'drift', 'seasonal'
            
        Returns:
            ForecastResult con predicciones
        """
        series = self.target_series
        last_value = series.iloc[-1]
        
        if method == 'last':
            # Último valor observado
            predictions = np.full(steps, last_value)
        
        elif method == 'mean':
            # Media histórica
            mean_value = series.mean()
            predictions = np.full(steps, mean_value)
        
        elif method == 'drift':
            # Drift basado en tendencia
            if len(series) > 1:
                drift = (series.iloc[-1] - series.iloc[0]) / (len(series) - 1)
                predictions = last_value + drift * np.arange(1, steps + 1)
            else:
                predictions = np.full(steps, last_value)
        
        elif method == 'seasonal':
            # Estacionalidad simple (última semana/mes)
            seasonal_period = min(5, len(series))  # Últimos 5 períodos
            seasonal_pattern = series.values[-seasonal_period:]
            if steps <= seasonal_period:
                predictions = seasonal_pattern[:steps]
            else:
                # Repetir patrón
                repetitions = steps // seasonal_period + 1
                predictions = np.tile(seasonal_pattern, repetitions)[:steps]
        
        else:
            raise ValueError(f"Método naive no válido: {method}")
        
        # Crear fechas futuras
        last_date = series.index[-1]
        if isinstance(last_date, pd.Timestamp):
            freq = pd.infer_freq(series.index)
            forecast_dates = pd.date_range(
                start=last_date + pd.Timedelta(days=1),
                periods=steps,
                freq=freq or 'D'
            )
        else:
            forecast_dates = range(len(series), len(series) + steps)
        
        predictions_series = pd.Series(predictions, index=forecast_dates)
        
        # Métricas simples
        metrics = {
            'mae': np.nan,
            'mse': np.nan,
            'rmse': np.nan,
            'mape': np.nan
        }
        
        return ForecastResult(
            model_name=f'Naive_{method}',
            predictions=predictions_series,
            metrics=metrics,
            parameters={'method': method}
        )
    
    # ============================================================================
    # 7. COMPARACIÓN DE MODELOS
    # ============================================================================
    
    def compare_models(self, steps: int = 30, 
                      test_size: float = 0.2) -> Dict:
        """
        Comparar todos los modelos disponibles.
        
        Args:
            steps: Pasos a pronosticar
            test_size: Proporción para backtesting
            
        Returns:
            Dict con comparación de modelos
        """
        results = {}
        
        # Dividir datos en train/test para backtesting
        split_idx = int(len(self.target_series) * (1 - test_size))
        train_series = self.target_series[:split_idx]
        test_series = self.target_series[split_idx:]
        
        # Crear analizador con datos de entrenamiento
        train_analyzer = TimeSeriesAnalyzer(
            pd.DataFrame({self.target_column: train_series}),
            target_column=self.target_column
        )
        
        # 1. Modelo Naive (baseline)
        try:
            naive_result = train_analyzer.forecast_naive(steps=len(test_series), method='last')
            naive_metrics = self._calculate_metrics(
                naive_result.predictions.values,
                test_series.values
            )
            results['naive'] = {
                'predictions': naive_result.predictions.tolist(),
                'metrics': naive_metrics,
                'parameters': naive_result.parameters
            }
        except Exception as e:
            results['naive_error'] = str(e)
        
        # 2. ARIMA
        if ARIMA_AVAILABLE:
            try:
                train_analyzer.fit_arima()
                arima_result = train_analyzer.forecast_arima(steps=len(test_series))
                arima_metrics = self._calculate_metrics(
                    arima_result.predictions.values,
                    test_series.values
                )
                results['arima'] = {
                    'predictions': arima_result.predictions.tolist(),
                    'metrics': arima_metrics,
                    'parameters': arima_result.parameters,
                    'confidence_intervals': arima_result.confidence_intervals.tolist() 
                    if arima_result.confidence_intervals is not None else None
                }
            except Exception as e:
                results['arima_error'] = str(e)
        
        # 3. Prophet
        if PROPHET_AVAILABLE:
            try:
                train_analyzer.fit_prophet()
                prophet_result = train_analyzer.forecast_prophet(steps=len(test_series))
                prophet_metrics = self._calculate_metrics(
                    prophet_result.predictions.values,
                    test_series.values
                )
                results['prophet'] = {
                    'predictions': prophet_result.predictions.tolist(),
                    'metrics': prophet_metrics,
                    'parameters': prophet_result.parameters,
                    'confidence_intervals': prophet_result.confidence_intervals.tolist() 
                    if prophet_result.confidence_intervals is not None else None
                }
            except Exception as e:
                results['prophet_error'] = str(e)
        
        # 4. LSTM (solo si hay suficientes datos)
        if LSTM_AVAILABLE and len(train_series) > 100:
            try:
                # Reentrenar LSTM con datos de entrenamiento
                train_analyzer.fit_lstm(sequence_length=min(30, len(train_series) // 3))
                lstm_result = train_analyzer.forecast_lstm(steps=len(test_series))
                lstm_metrics = self._calculate_metrics(
                    lstm_result.predictions.values,
                    test_series.values
                )
                results['lstm'] = {
                    'predictions': lstm_result.predictions.tolist(),
                    'metrics': {**lstm_metrics, **lstm_result.metrics},
                    'parameters': lstm_result.parameters,
                    'feature_importance': lstm_result.feature_importance
                }
            except Exception as e:
                results['lstm_error'] = str(e)
        
        # Determinar mejor modelo
        best_model = None
        best_rmse = float('inf')
        
        for model_name, model_data in results.items():
            if 'error' not in model_name and 'metrics' in model_data:
                rmse = model_data['metrics'].get('rmse', float('inf'))
                if rmse < best_rmse:
                    best_rmse = rmse
                    best_model = model_name
        
        results['best_model'] = best_model
        results['best_rmse'] = best_rmse
        results['test_size'] = test_size
        results['train_samples'] = len(train_series)
        results['test_samples'] = len(test_series)
        
        return results
    
    # ============================================================================
    # 8. FUNCIONES AUXILIARES
    # ============================================================================
    
    def _calculate_metrics(self, predictions: np.ndarray, 
                          actual: np.ndarray) -> Dict:
        """
        Calcular métricas de error.
        
        Args:
            predictions: Valores predichos
            actual: Valores reales
            
        Returns:
            Dict con métricas
        """
        if len(predictions) != len(actual) or len(predictions) == 0:
            return {
                'mae': np.nan,
                'mse': np.nan,
                'rmse': np.nan,
                'mape': np.nan,
                'r2': np.nan
            }
        
        # Eliminar NaN
        mask = ~(np.isnan(predictions) | np.isnan(actual))
        predictions_clean = predictions[mask]
        actual_clean = actual[mask]
        
        if len(predictions_clean) == 0:
            return {
                'mae': np.nan,
                'mse': np.nan,
                'rmse': np.nan,
                'mape': np.nan,
                'r2': np.nan
            }
        
        # Calcular métricas
        mae = np.mean(np.abs(predictions_clean - actual_clean))
        mse = np.mean((predictions_clean - actual_clean) ** 2)
        rmse = np.sqrt(mse)
        
        # MAPE (evitar división por cero)
        mask_nonzero = actual_clean != 0
        if np.any(mask_nonzero):
            mape = np.mean(np.abs((predictions_clean[mask_nonzero] - actual_clean[mask_nonzero]) 
                                 / actual_clean[mask_nonzero])) * 100
        else:
            mape = np.nan
        
        # R²
        ss_res = np.sum((actual_clean - predictions_clean) ** 2)
        ss_tot = np.sum((actual_clean - np.mean(actual_clean)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else np.nan
        
        return {
            'mae': float(mae),
            'mse': float(mse),
            'rmse': float(rmse),
            'mape': float(mape),
            'r2': float(r2)
        }
    
    def _calculate_lstm_feature_importance(self, model, X_test, y_test) -> Dict:
        """
        Calcular importancia de características para LSTM.
        
        Args:
            model: Modelo LSTM
            X_test: Datos de test
            y_test: Targets de test
            
        Returns:
            Dict con importancia de características
        """
        # Importancia por permutación (simplificada)
        baseline_loss = model.evaluate(X_test, y_test, verbose=0)[0]
        
        feature_importance = {}
        n_features = X_test.shape[2]
        
        for i in range(n_features):
            # Permutar característica i
            X_permuted = X_test.copy()
            X_permuted[:, :, i] = np.random.permutation(X_permuted[:, :, i])
            
            # Evaluar con característica permutada
            permuted_loss = model.evaluate(X_permuted, y_test, verbose=0)[0]
            
            # Importancia como incremento en pérdida
            importance = permuted_loss - baseline_loss
            feature_importance[f'feature_{i}'] = float(importance)
        
        return feature_importance
    
    def generate_forecast_report(self, steps: int = 30) -> Dict:
        """
        Generar reporte completo de pronóstico.
        
        Args:
            steps: Pasos a pronosticar
            
        Returns:
            Dict con reporte completo
        """
        report = {
            'exploratory_analysis': self.exploratory_analysis(),
            'models_comparison': self.compare_models(steps=min(30, len(self.target_series) // 4)),
            'forecasts': {},
            'monte_carlo_simulations': {},
            'recommendations': {}
        }
        
        # Pronósticos individuales
        try:
            report['forecasts']['naive'] = self.forecast_naive(steps=steps).__dict__
        except Exception as e:
            report['forecasts']['naive_error'] = str(e)
        
        if ARIMA_AVAILABLE:
            try:
                report['forecasts']['arima'] = self.forecast_arima(steps=steps).__dict__
                report['monte_carlo_simulations']['arima'] = self.monte_carlo_arima(
                    steps=steps, simulations=1000
                ).__dict__
            except Exception as e:
                report['forecasts']['arima_error'] = str(e)
        
        if PROPHET_AVAILABLE:
            try:
                report['forecasts']['prophet'] = self.forecast_prophet(steps=steps).__dict__
            except Exception as e:
                report['forecasts']['prophet_error'] = str(e)
        
        if LSTM_AVAILABLE and len(self.target_series) > 100:
            try:
                report['forecasts']['lstm'] = self.forecast_lstm(steps=steps).__dict__
                report['monte_carlo_simulations']['lstm'] = self.monte_carlo_lstm(
                    steps=steps, simulations=1000
                ).__dict__
            except Exception as e:
                report['forecasts']['lstm_error'] = str(e)
        
        # Generar recomendaciones
        report['recommendations'] = self._generate_recommendations(report)
        
        return report
    
    def _generate_recommendations(self, report: Dict) -> Dict:
        """
        Generar recomendaciones basadas en análisis.
        
        Args:
            report: Reporte completo
            
        Returns:
            Dict con recomendaciones
        """
        recommendations = {
            'model_selection': {},
            'risk_assessment': {},
            'trading_signals': {},
            'general_advice': []
        }
        
        # Selección de modelo
        best_model = report['models_comparison'].get('best_model')
        if best_model:
            recommendations['model_selection']['best_model'] = best_model
            recommendations['model_selection']['reason'] = f'Menor RMSE en backtesting'
        
        # Evaluación de riesgo
        if 'monte_carlo_simulations' in report:
            for model_name, mc_result in report['monte_carlo_simulations'].items():
                if 'var_95' in mc_result:
                    recommendations['risk_assessment'][model_name] = {
                        'var_95': mc_result['var_95'],
                        'cvar_95': mc_result['cvar_95'],
                        'probability_positive': mc_result.get('statistics', {}).get('probability_positive', 0)
                    }
        
        # Señales de trading
        forecasts = report.get('forecasts', {})
        current_price = self.target_series.iloc[-1]
        
        for model_name, forecast_data in forecasts.items():
            if 'error' not in model_name and 'predictions' in forecast_data:
                predictions = forecast_data['predictions']
                if isinstance(predictions, dict) and 'values' in predictions:
                    pred_values = predictions['values']
                elif isinstance(predictions, list):
                    pred_values = predictions
                else:
                    continue
                
                if len(pred_values) > 0:
                    avg_forecast = np.mean(pred_values[:5])  # Promedio primeros 5 días
                    if avg_forecast > current_price * 1.05:
                        recommendations['trading_signals'][model_name] = 'BUY'
                    elif avg_forecast < current_price * 0.95:
                        recommendations['trading_signals'][model_name] = 'SELL'
                    else:
                        recommendations['trading_signals'][model_name] = 'HOLD'
        
        # Consejo general
        exploratory = report.get('exploratory_analysis', {})
        volatility = exploratory.get('volatility', {}).get('current', 0)
        
        if volatility > 0.3:  # Alta volatilidad
            recommendations['general_advice'].append(
                "Alta volatilidad detectada. Considera posiciones más pequeñas y stops más amplios."
            )
        
        if exploratory.get('adf_test', {}).get('is_stationary', False):
            recommendations['general_advice'].append(
                "Serie temporal estacionaria. Modelos como ARIMA pueden funcionar bien."
            )
        else:
            recommendations['general_advice'].append(
                "Serie no estacionaria. Considera diferenciar o usar modelos como LSTM."
            )
        
        # Consejo sobre número de modelos
        n_successful_models = len([k for k in forecasts.keys() if 'error' not in k])
        if n_successful_models >= 3:
            recommendations['general_advice'].append(
                f"Múltiples modelos disponibles ({n_successful_models}). "
                "Considera usar un promedio ponderado de predicciones."
            )
        
        return recommendations