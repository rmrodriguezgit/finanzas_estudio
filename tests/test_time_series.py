"""
tests/test_time_series.py - Tests para series temporales
"""

import unittest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.time_series_models import TimeSeriesAnalyzer, ForecastResult, MonteCarloResult


class TestTimeSeriesModels(unittest.TestCase):
    """Tests para modelos de series temporales."""
    
    def setUp(self):
        """Crear datos de prueba para series temporales."""
        dates = pd.date_range('2022-01-01', periods=200, freq='D')
        
        # Crear serie temporal con tendencia y estacionalidad
        trend = np.linspace(100, 200, 200)
        seasonal = 10 * np.sin(np.linspace(0, 4*np.pi, 200))
        noise = np.random.normal(0, 5, 200)
        
        prices = trend + seasonal + noise
        
        self.df = pd.DataFrame({
            'Open': prices + np.random.normal(0, 2, 200),
            'High': prices + np.abs(np.random.normal(2, 1, 200)),
            'Low': prices - np.abs(np.random.normal(2, 1, 200)),
            'Close': prices,
            'Volume': np.random.randint(1000000, 10000000, 200)
        }, index=dates)
        
        self.analyzer = TimeSeriesAnalyzer(self.df, target_column='Close')
    
    def test_exploratory_analysis(self):
        """Test análisis exploratorio."""
        exploration = self.analyzer.exploratory_analysis()
        
        # Verificar estadísticas básicas
        self.assertIn('count', exploration)
        self.assertIn('mean', exploration)
        self.assertIn('std', exploration)
        self.assertIn('start_date', exploration)
        self.assertIn('end_date', exploration)
        
        # Verificar que haya datos
        self.assertEqual(exploration['count'], 200)
        self.assertGreater(exploration['mean'], 0)
    
    def test_prepare_features(self):
        """Test preparación de características."""
        features_df = self.analyzer.prepare_features()
        
        # Verificar que se crearon características
        self.assertGreater(len(features_df.columns), 5)  # Más que las columnas originales
        
        # Verificar características específicas
        expected_features = ['lag_1', 'sma_20', 'returns', 'volatility_20']
        for feature in expected_features:
            self.assertIn(feature, features_df.columns)
        
        # Verificar que no hay NaN (excepto quizás al inicio)
        self.assertLess(features_df.isna().sum().sum(), len(features_df) * 0.1)
    
    def test_forecast_naive(self):
        """Test pronóstico naive."""
        result = self.analyzer.forecast_naive(steps=10, method='last')
        
        self.assertEqual(result.model_name, 'Naive_last')
        self.assertEqual(len(result.predictions), 10)
        self.assertIsNotNone(result.metrics)
        
        # Verificar que todas las predicciones son iguales (para 'last')
        predictions = result.predictions.values
        self.assertTrue(np.allclose(predictions, predictions[0]))
    
    def test_compare_models(self):
        """Test comparación de modelos."""
        # Solo probar con datos pequeños para velocidad
        small_df = self.df.iloc[:100]
        small_analyzer = TimeSeriesAnalyzer(small_df, target_column='Close')
        
        comparison = small_analyzer.compare_models(steps=10, test_size=0.3)
        
        # Verificar estructura
        self.assertIn('best_model', comparison)
        self.assertIn('best_rmse', comparison)
        self.assertIn('test_size', comparison)
        
        # Verificar que se compararon algunos modelos
        model_count = len([k for k in comparison.keys() 
                          if not k.startswith('_') and k not in 
                          ['best_model', 'best_rmse', 'test_size', 'train_samples', 'test_samples']])
        self.assertGreater(model_count, 0)
    
    def test_generate_forecast_report(self):
        """Test generación de reporte completo."""
        # Solo probar con datos pequeños
        small_df = self.df.iloc[:100]
        small_analyzer = TimeSeriesAnalyzer(small_df, target_column='Close')
        
        report = small_analyzer.generate_forecast_report(steps=10)
        
        # Verificar secciones del reporte
        self.assertIn('exploratory_analysis', report)
        self.assertIn('models_comparison', report)
        self.assertIn('forecasts', report)
        self.assertIn('recommendations', report)
        
        # Verificar que hay algún pronóstico
        self.assertGreater(len(report.get('forecasts', {})), 0)
    
    def test_metrics_calculation(self):
        """Test cálculo de métricas."""
        # Datos de prueba
        predictions = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        actual = np.array([1.1, 1.9, 3.2, 3.8, 5.1])
        
        # Usar método privado mediante reflection
        metrics = self.analyzer._calculate_metrics(predictions, actual)
        
        # Verificar métricas
        self.assertIn('mae', metrics)
        self.assertIn('mse', metrics)
        self.assertIn('rmse', metrics)
        self.assertIn('mape', metrics)
        self.assertIn('r2', metrics)
        
        # Verificar que los valores son razonables
        self.assertGreater(metrics['mae'], 0)
        self.assertLess(metrics['mae'], 1)  # Error pequeño para datos cercanos
        self.assertGreater(metrics['r2'], 0.5)  # R² debería ser alto para datos correlacionados


class TestTimeSeriesAPIIntegration(unittest.TestCase):
    """Tests de integración para API de series temporales."""
    
    def setUp(self):
        """Configurar app de prueba."""
        from app import create_app
        self.app = create_app('testing')
        self.client = self.app.test_client()
        self.app.testing = True
    
    def test_explore_endpoint(self):
        """Test endpoint de exploración."""
        # Datos de prueba
        test_data = {
            'ticker': 'TEST',
            'data': [
                {'Date': '2023-01-01', 'Close': 100},
                {'Date': '2023-01-02', 'Close': 102},
                {'Date': '2023-01-03', 'Close': 101},
                {'Date': '2023-01-04', 'Close': 103},
                {'Date': '2023-01-05', 'Close': 105}
            ],
            'target_column': 'Close'
        }
        
        response = self.client.post('/api/time-series/explore', 
                                  json=test_data)
        
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        
        # Verificar respuesta
        self.assertIn('exploratory_analysis', data)
        self.assertIn('features_summary', data)
        self.assertEqual(data['ticker'], 'TEST')
    
    def test_forecast_endpoint_basic(self):
        """Test endpoint básico de pronóstico."""
        test_data = {
            'ticker': 'TEST',
            'data': [
                {'Date': '2023-01-01', 'Close': 100},
                {'Date': '2023-01-02', 'Close': 102},
                {'Date': '2023-01-03', 'Close': 101},
                {'Date': '2023-01-04', 'Close': 103},
                {'Date': '2023-01-05', 'Close': 105}
            ] * 20,  # 100 puntos de datos
            'target_column': 'Close',
            'steps': 5,
            'models': ['naive'],
            'include_monte_carlo': False
        }
        
        response = self.client.post('/api/time-series/forecast', 
                                  json=test_data)
        
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        
        # Verificar estructura básica
        self.assertIn('forecasts', data)
        self.assertIn('metadata', data)
        self.assertIn('exploratory_analysis', data)
    
    def test_compare_endpoint(self):
        """Test endpoint de comparación."""
        test_data = {
            'ticker': 'TEST',
            'data': [
                {'Date': '2023-01-01', 'Close': 100},
                {'Date': '2023-01-02', 'Close': 102},
                {'Date': '2023-01-03', 'Close': 101},
                {'Date': '2023-01-04', 'Close': 103},
                {'Date': '2023-01-05', 'Close': 105}
            ] * 40,  # 200 puntos de datos
            'target_column': 'Close',
            'test_size': 0.2
        }
        
        response = self.client.post('/api/time-series/compare', 
                                  json=test_data)
        
        # Puede devolver 400 si no hay suficientes datos para algunos modelos
        self.assertIn(response.status_code, [200, 400])
        
        if response.status_code == 200:
            data = response.get_json()
            self.assertIn('comparison_results', data)
            self.assertIn('metadata', data)


if __name__ == '__main__':
    unittest.main()