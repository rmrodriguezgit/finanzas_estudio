"""
backend/time_series_api.py - API específica para series temporales
"""

from flask import request, jsonify, current_app
from backend import api_blueprint
from backend.time_series_models import TimeSeriesAnalyzer
import pandas as pd
import numpy as np
from datetime import datetime
import traceback
from dataclasses import asdict, is_dataclass
from typing import Any
import math


def sanitize(value: Any):
    """Convertir objeto a formato JSON-safe."""
    if value is None:
        return None
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, dict):
        return {k: sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [sanitize(v) for v in value]
    if isinstance(value, pd.Series):
        series = value.copy()
        series = series.where(pd.notna(series), None)
        if isinstance(series.index, pd.DatetimeIndex):
            return {idx.isoformat(): sanitize(val) for idx, val in series.items()}
        return series.to_list()
    if isinstance(value, pd.DataFrame):
        df = value.copy().where(pd.notna(value), None)
        return df.to_dict(orient='records')
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return sanitize(value.tolist())
    if isinstance(value, (np.generic,)):
        return value.item()
    if isinstance(value, datetime):
        return value.isoformat()
    if is_dataclass(value):
        return sanitize(asdict(value))
    return value


@api_blueprint.route('/time-series/explore', methods=['POST'])
def explore_time_series():
    """
    Análisis exploratorio de serie temporal.
    
    POST /api/time-series/explore
    {
        "ticker": "AAPL",
        "data": [...],  # Datos históricos
        "target_column": "Close"
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'data' not in data:
            return jsonify({'error': 'Datos requeridos'}), 400
        
        # Convertir a DataFrame
        df_data = data['data']
        df = pd.DataFrame(df_data)
        
        # Configurar índice de tiempo
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
            df.set_index('Date', inplace=True)
        
        target_column = data.get('target_column', 'Close')
        period = data.get('period', 'custom')
        
        # Crear analizador
        cache_key = f"{data.get('ticker','UNKNOWN')}_{period}_{len(df)}"
        analyzer = TimeSeriesAnalyzer(df, target_column=target_column, cache_key=cache_key)
        
        # Análisis exploratorio
        exploration = analyzer.exploratory_analysis()
        
        # Preparar características
        features_df = analyzer.prepare_features()
        features_summary = {
            'total_features': len(features_df.columns),
            'feature_names': features_df.columns.tolist(),
            'sample_size': len(features_df)
        }
        
        response = {
            'ticker': data.get('ticker', 'UNKNOWN'),
            'exploratory_analysis': exploration,
            'features_summary': features_summary,
            'available_columns': df.columns.tolist(),
            'data_points': len(df)
        }
        
        return jsonify(sanitize(response))
        
    except Exception as e:
        current_app.logger.error(f"Error en exploración de series temporales: {str(e)}")
        current_app.logger.error(traceback.format_exc())
        return jsonify({'error': str(e)}), 500


@api_blueprint.route('/time-series/forecast', methods=['POST'])
def forecast_time_series():
    """
    Pronóstico completo con múltiples modelos.
    
    POST /api/time-series/forecast
    {
        "ticker": "AAPL",
        "data": [...],
        "target_column": "Close",
        "steps": 30,
        "models": ["arima", "prophet", "lstm", "naive"],
        "include_monte_carlo": true
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'data' not in data:
            return jsonify({'error': 'Datos requeridos'}), 400
        
        # Convertir a DataFrame
        df_data = data['data']
        df = pd.DataFrame(df_data)
        
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
            df.set_index('Date', inplace=True)
        
        target_column = data.get('target_column', 'Close')
        steps = data.get('steps', 30)
        requested_models = data.get('models', ['arima', 'prophet', 'lstm', 'naive'])
        
        # Validar que haya suficientes datos
        if len(df) < 50:
            return jsonify({'error': 'Se necesitan al menos 50 puntos de datos'}), 400
        
        # Crear analizador
        cache_key = f"{data.get('ticker','UNKNOWN')}_{steps}_{len(df)}"
        analyzer = TimeSeriesAnalyzer(df, target_column=target_column, cache_key=cache_key)
        
        # Generar reporte completo
        report = analyzer.generate_forecast_report(steps=steps)
        
        # Filtrar modelos según solicitud
        if 'forecasts' in report:
            filtered_forecasts = {}
            for model in requested_models:
                if model in report['forecasts']:
                    filtered_forecasts[model] = report['forecasts'][model]
                elif f'{model}_error' in report['forecasts']:
                    filtered_forecasts[f'{model}_error'] = report['forecasts'][f'{model}_error']
            report['forecasts'] = filtered_forecasts
        
        # Filtrar simulaciones Monte Carlo
        
        # Agregar metadatos
        report['metadata'] = {
            'ticker': data.get('ticker', 'UNKNOWN'),
            'target_column': target_column,
            'forecast_steps': steps,
            'models_requested': requested_models,
            'data_points': len(df),
            'analysis_date': datetime.now().isoformat()
        }
        
        return jsonify(sanitize(report))
        
    except Exception as e:
        current_app.logger.error(f"Error en pronóstico de series temporales: {str(e)}")
        current_app.logger.error(traceback.format_exc())
        return jsonify({'error': str(e)}), 500


@api_blueprint.route('/time-series/compare', methods=['POST'])
def compare_time_series_models():
    """
    Comparación de modelos con backtesting.
    
    POST /api/time-series/compare
    {
        "ticker": "AAPL",
        "data": [...],
        "target_column": "Close",
        "test_size": 0.2
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'data' not in data:
            return jsonify({'error': 'Datos requeridos'}), 400
        
        df_data = data['data']
        df = pd.DataFrame(df_data)
        
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
            df.set_index('Date', inplace=True)
        
        target_column = data.get('target_column', 'Close')
        test_size = data.get('test_size', 0.2)
        
        # Validar tamaño mínimo
        if len(df) < 100:
            return jsonify({'error': 'Se necesitan al menos 100 puntos de datos para comparación'}), 400
        
        cache_key = f"{data.get('ticker','UNKNOWN')}_{data.get('period','custom')}_{len(df)}"
        analyzer = TimeSeriesAnalyzer(df, target_column=target_column, cache_key=cache_key)
        
        # Comparar modelos
        comparison = analyzer.compare_models(test_size=test_size)
        
        # Formatear respuesta
        response = {
            'comparison_results': comparison,
            'metadata': {
                'ticker': data.get('ticker', 'UNKNOWN'),
                'target_column': target_column,
                'test_size': test_size,
                'total_samples': len(df),
                'test_samples': int(len(df) * test_size),
                'train_samples': len(df) - int(len(df) * test_size)
            }
        }
        
        return jsonify(sanitize(response))
        
    except Exception as e:
        current_app.logger.error(f"Error en comparación de modelos: {str(e)}")
        return jsonify({'error': str(e)}), 500


@api_blueprint.route('/time-series/monte-carlo', methods=['POST'])
def monte_carlo_simulation():
    """
    Simulación Monte Carlo para un modelo específico.
    
    POST /api/time-series/monte-carlo
    {
        "ticker": "AAPL",
        "data": [...],
        "target_column": "Close",
        "model": "arima",  # o "lstm"
        "steps": 30,
        "simulations": 1000,
        "confidence_level": 0.95
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'data' not in data:
            return jsonify({'error': 'Datos requeridos'}), 400
        
        df_data = data['data']
        df = pd.DataFrame(df_data)
        
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
            df.set_index('Date', inplace=True)
        
        target_column = data.get('target_column', 'Close')
        model_type = data.get('model', 'arima').lower()
        steps = data.get('steps', 30)
        simulations = data.get('simulations', 1000)
        confidence_level = data.get('confidence_level', 0.95)
        
        cache_key = f"{data.get('ticker','UNKNOWN')}_mc_{model_type}_{len(df)}"
        analyzer = TimeSeriesAnalyzer(df, target_column=target_column, cache_key=cache_key)
        
        # Ejecutar simulación Monte Carlo según modelo
        if model_type == 'arima':
            # Asegurar que ARIMA esté disponible
            from backend.time_series_models import ARIMA_AVAILABLE
            if not ARIMA_AVAILABLE:
                return jsonify({'error': 'ARIMA no disponible. Instala statsmodels y pmdarima'}), 400
            
            # Ajustar modelo
            analyzer.fit_arima()
            
            # Simulación Monte Carlo
            mc_result = analyzer.monte_carlo_arima(
                steps=steps,
                simulations=simulations,
                confidence_level=confidence_level
            )
            
        elif model_type == 'lstm':
            # Asegurar que LSTM esté disponible
            from backend.time_series_models import LSTM_AVAILABLE
            if not LSTM_AVAILABLE:
                return jsonify({'error': 'LSTM no disponible. Instala tensorflow'}), 400
            
            # Ajustar modelo
            analyzer.fit_lstm()
            
            # Simulación Monte Carlo
            mc_result = analyzer.monte_carlo_lstm(
                steps=steps,
                simulations=simulations,
                confidence_level=confidence_level
            )
            
        else:
            return jsonify({'error': f'Modelo no soportado: {model_type}'}), 400
        
        # Formatear respuesta
        response = {
            'monte_carlo_results': {
                'model': model_type,
                'steps': steps,
                'simulations': simulations,
                'confidence_level': confidence_level,
                'mean_forecast': mc_result.mean_forecast.tolist(),
                'confidence_intervals': {
                    'lower': mc_result.confidence_intervals['lower'].tolist(),
                    'upper': mc_result.confidence_intervals['upper'].tolist()
                },
                'risk_metrics': {
                    'var_95': float(mc_result.var_95) if mc_result.var_95 is not None else None,
                    'cvar_95': float(mc_result.cvar_95) if mc_result.cvar_95 is not None else None
                },
                'statistics': mc_result.statistics
            },
            'metadata': {
                'ticker': data.get('ticker', 'UNKNOWN'),
                'target_column': target_column,
                'current_price': float(df[target_column].iloc[-1]),
                'simulation_date': datetime.now().isoformat()
            }
        }
        
        return jsonify(sanitize(response))
        
    except Exception as e:
        current_app.logger.error(f"Error en simulación Monte Carlo: {str(e)}")
        return jsonify({'error': str(e)}), 500


@api_blueprint.route('/time-series/predict', methods=['POST'])
def predict_single_model():
    """
    Pronóstico con un modelo específico.
    
    POST /api/time-series/predict
    {
        "ticker": "AAPL",
        "data": [...],
        "target_column": "Close",
        "model": "arima",  # "prophet", "lstm", "naive"
        "steps": 30,
        "model_params": {}  # Parámetros específicos del modelo
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'data' not in data:
            return jsonify({'error': 'Datos requeridos'}), 400
        
        df_data = data['data']
        df = pd.DataFrame(df_data)
        
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
            df.set_index('Date', inplace=True)
        
        target_column = data.get('target_column', 'Close')
        model_type = data.get('model', 'arima').lower()
        steps = data.get('steps', 30)
        model_params = data.get('model_params', {})
        
        analyzer = TimeSeriesAnalyzer(df, target_column=target_column)
        forecast_result = None
        
        # Pronóstico según modelo
        if model_type == 'arima':
            # Parámetros ARIMA
            order = model_params.get('order', (1, 1, 1))
            seasonal_order = model_params.get('seasonal_order')
            auto_select = model_params.get('auto_select', True)
            
            analyzer.fit_arima(
                order=tuple(order) if isinstance(order, list) else order,
                seasonal_order=tuple(seasonal_order) if isinstance(seasonal_order, list) else seasonal_order,
                auto_select=auto_select
            )
            forecast_result = analyzer.forecast_arima(steps=steps)
            
        elif model_type == 'prophet':
            # Parámetros Prophet
            include_regressors = model_params.get('include_regressors')
            changepoint_prior_scale = model_params.get('changepoint_prior_scale', 0.05)
            seasonality_mode = model_params.get('seasonality_mode', 'additive')
            
            analyzer.fit_prophet(
                include_regressors=include_regressors,
                changepoint_prior_scale=changepoint_prior_scale,
                seasonality_mode=seasonality_mode
            )
            forecast_result = analyzer.forecast_prophet(steps=steps)
            
        elif model_type == 'lstm':
            # Parámetros LSTM
            sequence_length = model_params.get('sequence_length', 60)
            lstm_units = model_params.get('lstm_units', [50, 50])
            epochs = model_params.get('epochs', 100)
            batch_size = model_params.get('batch_size', 32)
            
            analyzer.fit_lstm(
                sequence_length=sequence_length,
                lstm_units=lstm_units,
                epochs=epochs,
                batch_size=batch_size
            )
            forecast_result = analyzer.forecast_lstm(steps=steps)
            
        elif model_type == 'naive':
            # Método naive
            method = model_params.get('method', 'last')
            forecast_result = analyzer.forecast_naive(steps=steps, method=method)
            
        else:
            return jsonify({'error': f'Modelo no soportado: {model_type}'}), 400
        
        if forecast_result is None:
            return jsonify({'error': 'No se pudo generar el pronóstico'}), 500
        
        # Convertir a dict serializable
        result_dict = {
            'model_name': forecast_result.model_name,
            'predictions': forecast_result.predictions.tolist(),
            'prediction_dates': forecast_result.predictions.index.tolist(),
            'metrics': forecast_result.metrics,
            'parameters': forecast_result.parameters,
            'current_price': float(df[target_column].iloc[-1])
        }
        
        if forecast_result.confidence_intervals is not None:
            result_dict['confidence_intervals'] = forecast_result.confidence_intervals.tolist()
        
        if forecast_result.feature_importance is not None:
            result_dict['feature_importance'] = forecast_result.feature_importance
        
        if forecast_result.residuals is not None:
            result_dict['residuals'] = forecast_result.residuals.tolist()
        
        response = {
            'forecast': result_dict,
            'metadata': {
                'ticker': data.get('ticker', 'UNKNOWN'),
                'model': model_type,
                'steps': steps,
                'target_column': target_column,
                'forecast_date': datetime.now().isoformat()
            }
        }
        
        return jsonify(response)
        
    except Exception as e:
        current_app.logger.error(f"Error en pronóstico individual: {str(e)}")
        return jsonify({'error': str(e)}), 500
