"""
tests/test_basic.py - Tests básicos para la aplicación
"""

import unittest
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import create_app
from backend.data_manager import DataManager


class TestBasicFunctionality(unittest.TestCase):
    """Tests básicos de funcionalidad."""
    
    def setUp(self):
        """Configuración antes de cada test."""
        self.app = create_app('testing')
        self.client = self.app.test_client()
        self.app.testing = True
        
    def test_health_endpoint(self):
        """Test del endpoint de salud."""
        response = self.client.get('/api/health')
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIn('status', data)
        self.assertEqual(data['status'], 'healthy')
    
    def test_api_status(self):
        """Test del endpoint de estado de API."""
        response = self.client.get('/api/status')
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIn('endpoints', data)
        self.assertIsInstance(data['endpoints'], list)
    
    def test_main_routes(self):
        """Test de rutas principales."""
        routes = ['/', '/data-explorer', '/strategy-simulator', '/portfolio-builder']
        
        for route in routes:
            with self.subTest(route=route):
                response = self.client.get(route)
                self.assertEqual(response.status_code, 200)
    
    def test_data_manager_validation(self):
        """Test de validación de tickers."""
        dm = DataManager()
        
        # Tickers válidos
        valid_tickers = ['AAPL', 'MSFT', 'GOOGL']
        for ticker in valid_tickers:
            self.assertTrue(dm.validate_ticker(ticker))
        
        # Tickers inválidos
        invalid_tickers = ['', 'AAPL123', 'AAPL-MSFT', '123', 'A' * 11]
        for ticker in invalid_tickers:
            self.assertFalse(dm.validate_ticker(ticker))
    
    def test_error_handling(self):
        """Test de manejo de errores."""
        # Ruta inexistente
        response = self.client.get('/ruta-inexistente')
        self.assertEqual(response.status_code, 404)
        
        # Ticker inválido en API
        response = self.client.get('/api/stock/INVALID_TICKER')
        self.assertEqual(response.status_code, 400)


class TestStrategySimulator(unittest.TestCase):
    """Tests del simulador de estrategias."""
    
    def setUp(self):
        """Configuración antes de cada test."""
        from backend.strategy_simulator import StrategySimulator
        self.simulator = StrategySimulator()
    
    def test_buy_hold_calculation(self):
        """Test de cálculo básico de Buy & Hold."""
        import pandas as pd
        import numpy as np
        
        # Crear datos de prueba
        dates = pd.date_range('2022-01-01', periods=100, freq='D')
        prices = np.linspace(100, 200, 100)
        
        df = pd.DataFrame({
            'Close': prices
        }, index=dates)
        
        # Calcular returns para la simulación
        df['Returns'] = df['Close'].pct_change()
        
        result = self.simulator.buy_and_hold(df, initial_investment=10000)
        
        # Verificar que se calcularon todas las métricas
        self.assertIsNotNone(result)
        self.assertGreater(result.final_value, 0)
        self.assertIsNotNone(result.total_return)
        self.assertIsNotNone(result.cagr)
        self.assertIsNotNone(result.max_drawdown)
    
    def test_metrics_calculation(self):
        """Test de cálculo de métricas."""
        import pandas as pd
        import numpy as np
        
        # Crear datos de prueba con returns
        dates = pd.date_range('2022-01-01', periods=50, freq='D')
        returns = np.random.normal(0.001, 0.02, 50)
        
        df = pd.DataFrame({
            'Close': 100 * (1 + returns).cumprod(),
            'Returns': returns
        }, index=dates)
        
        metrics = self.simulator.calculate_metrics(df)
        
        # Verificar que se calcularon métricas clave
        expected_metrics = ['total_return_percent', 'annual_volatility_percent', 
                          'sharpe_ratio', 'max_drawdown_percent']
        
        for metric in expected_metrics:
            self.assertIn(metric, metrics)


if __name__ == '__main__':
    unittest.main()