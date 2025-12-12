"""
tests/test_technical_analysis.py - Tests para análisis técnico
"""

import unittest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.technical_analysis import TechnicalAnalyzer, IndicatorType
from backend.candle_patterns import CandlePatternDetector


class TestTechnicalAnalysis(unittest.TestCase):
    """Tests para análisis técnico."""
    
    def setUp(self):
        """Crear datos de prueba."""
        dates = pd.date_range('2023-01-01', periods=100, freq='D')
        
        # Crear tendencia alcista con algo de ruido
        base_prices = np.linspace(100, 200, 100)
        noise = np.random.normal(0, 2, 100)
        closes = base_prices + noise
        
        # Crear datos OHLC simulados
        self.df = pd.DataFrame({
            'Open': closes + np.random.normal(0, 1, 100),
            'High': closes + np.abs(np.random.normal(2, 1, 100)),
            'Low': closes - np.abs(np.random.normal(2, 1, 100)),
            'Close': closes,
            'Volume': np.random.randint(1000000, 10000000, 100)
        }, index=dates)
        
        self.analyzer = TechnicalAnalyzer(self.df)
    
    def test_sma_calculation(self):
        """Test cálculo de SMA."""
        sma = self.analyzer.calculate_sma(20)
        
        self.assertEqual(sma.name, 'SMA_20')
        self.assertEqual(sma.type, IndicatorType.TREND)
        self.assertEqual(len(sma.data), 100)
        self.assertIsNotNone(sma.value)
        
        # Verificar que SMA es más suave que los precios
        price_std = self.df['Close'].std()
        sma_std = sma.data.std()
        self.assertLess(sma_std, price_std)
    
    def test_ema_calculation(self):
        """Test cálculo de EMA."""
        ema = self.analyzer.calculate_ema(20)
        
        self.assertEqual(ema.name, 'EMA_20')
        self.assertEqual(ema.type, IndicatorType.TREND)
        self.assertEqual(len(ema.data), 100)
        self.assertIsNotNone(ema.value)
        
        # EMA debería responder más rápido que SMA
        sma = self.analyzer.calculate_sma(20)
        ema_recent = ema.data.iloc[-5:].mean()
        sma_recent = sma.data.iloc[-5:].mean()
        
        # EMA debería estar más cerca del precio actual
        current_price = self.df['Close'].iloc[-1]
        ema_diff = abs(current_price - ema_recent)
        sma_diff = abs(current_price - sma_recent)
        
        self.assertLess(ema_diff, sma_diff)
    
    def test_rsi_calculation(self):
        """Test cálculo de RSI."""
        rsi = self.analyzer.calculate_rsi(14)
        
        self.assertEqual(rsi.name, 'RSI_14')
        self.assertEqual(rsi.type, IndicatorType.MOMENTUM)
        
        # RSI debe estar entre 0 y 100
        self.assertGreaterEqual(rsi.value, 0)
        self.assertLessEqual(rsi.value, 100)
        
        # En tendencia alcista, RSI debería estar sobre 50
        self.assertGreater(rsi.value, 50)
    
    def test_macd_calculation(self):
        """Test cálculo de MACD."""
        macd = self.analyzer.calculate_macd()
        
        self.assertIn('macd_line', macd)
        self.assertIn('signal_line', macd)
        self.assertIn('histogram', macd)
        self.assertIn('current_values', macd)
        
        # Las listas deben tener la misma longitud
        self.assertEqual(len(macd['macd_line']), 100)
        self.assertEqual(len(macd['signal_line']), 100)
        self.assertEqual(len(macd['histogram']), 100)
        
        # Señal actual debe ser válida
        self.assertIn(macd['current_signal'], ['BULLISH', 'BEARISH', None])
    
    def test_bollinger_bands(self):
        """Test cálculo de Bandas de Bollinger."""
        bb = self.analyzer.calculate_bollinger_bands()
        
        self.assertIn('upper_band', bb)
        self.assertIn('middle_band', bb)
        self.assertIn('lower_band', bb)
        
        # Verificar relaciones
        for i in range(len(bb['upper_band'])):
            if not pd.isna(bb['upper_band'][i]):
                self.assertGreaterEqual(bb['upper_band'][i], bb['middle_band'][i])
                self.assertGreaterEqual(bb['middle_band'][i], bb['lower_band'][i])
    
    def test_fibonacci_retracement(self):
        """Test cálculo de Fibonacci."""
        fib = self.analyzer.calculate_fibonacci_retracement()
        
        self.assertIn('high_price', fib)
        self.assertIn('low_price', fib)
        self.assertIn('levels', fib)
        
        # Los niveles deben estar ordenados
        fib_levels = list(fib['levels'].values())
        self.assertEqual(sorted(fib_levels, reverse=True), fib_levels)
        
        # El precio actual debe estar entre high y low
        current_price = fib['current_price']
        self.assertGreaterEqual(current_price, fib['low_price'])
        self.assertLessEqual(current_price, fib['high_price'])
    
    def test_support_resistance(self):
        """Test identificación de soportes y resistencias."""
        sr = self.analyzer.calculate_support_resistance()
        
        self.assertIsInstance(sr.support_levels, list)
        self.assertIsInstance(sr.resistance_levels, list)
        self.assertIn('supports', sr.strength)
        self.assertIn('resistances', sr.strength)
        
        # Los niveles deben ser razonables
        for level in sr.support_levels:
            self.assertLessEqual(level, self.df['High'].max())
            self.assertGreaterEqual(level, self.df['Low'].min())
    
    def test_candlestick_patterns(self):
        """Test detección de patrones de velas."""
        patterns = self.analyzer.analyze_candlestick_patterns()
        
        self.assertIsInstance(patterns, list)
        
        # Verificar estructura de patrones detectados
        for pattern in patterns:
            self.assertIn('date', pattern)
            self.assertIn('pattern', pattern)
            self.assertIn('price', pattern)
            self.assertIn('description', pattern)
    
    def test_comprehensive_analysis(self):
        """Test análisis completo."""
        analysis = self.analyzer.comprehensive_analysis()
        
        # Verificar estructura básica
        required_sections = [
            'summary', 'trend_indicators', 'momentum_indicators',
            'volatility_indicators', 'support_resistance',
            'candlestick_patterns', 'signals'
        ]
        
        for section in required_sections:
            self.assertIn(section, analysis)
        
        # El resumen debe contener información clave
        summary = analysis['summary']
        self.assertIn('current_price', summary)
        self.assertIn('trend', summary)
        self.assertIn('recommendation', summary)


class TestCandlePatternDetector(unittest.TestCase):
    """Tests para detector de patrones de velas."""
    
    def setUp(self):
        """Crear datos de velas específicas para testing."""
        dates = pd.date_range('2023-01-01', periods=10, freq='D')
        
        # Crear un patrón Hammer específico
        data = {
            'Open': [100, 101, 102, 103, 104, 105, 106, 107, 108, 109],
            'High': [102, 103, 104, 105, 106, 107, 108, 109, 110, 111],
            'Low': [98, 99, 100, 101, 102, 95, 104, 105, 106, 107],  # Hammer en índice 5
            'Close': [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]
        }
        
        # Crear un Hammer (cuerpo pequeño, sombra inferior larga)
        data['Low'][5] = 95  # Sombra inferior larga
        data['Close'][5] = 105.5  # Cuerpo pequeño
        
        self.df = pd.DataFrame(data, index=dates)
        self.detector = CandlePatternDetector(self.df)
    
    def test_hammer_detection(self):
        """Test detección de patrón Hammer."""
        patterns = self.detector.detect_all_patterns()
        
        hammer_found = any(p['pattern'] == 'HAMMER' for p in patterns)
        self.assertTrue(hammer_found, "Hammer no detectado")
    
    def test_pattern_structure(self):
        """Test estructura de patrones detectados."""
        patterns = self.detector.detect_all_patterns()
        
        for pattern in patterns:
            self.assertIn('date', pattern)
            self.assertIn('pattern', pattern)
            self.assertIn('description', pattern)
            self.assertIn('price', pattern)
            self.assertIn('open', pattern)
            self.assertIn('high', pattern)
            self.assertIn('low', pattern)
            self.assertIn('close', pattern)


if __name__ == '__main__':
    unittest.main()