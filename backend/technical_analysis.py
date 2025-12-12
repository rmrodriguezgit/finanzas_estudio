"""
backend/technical_analysis.py - Análisis Técnico (Unidad 4)
Implementa todos los indicadores técnicos del temario.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from enum import Enum
import warnings
warnings.filterwarnings('ignore')


class IndicatorType(Enum):
    """Tipos de indicadores técnicos."""
    TREND = "trend"
    MOMENTUM = "momentum"
    VOLATILITY = "volatility"
    VOLUME = "volume"
    SUPPORT_RESISTANCE = "support_resistance"


@dataclass
class IndicatorResult:
    """Resultado de cálculo de indicador."""
    name: str
    type: IndicatorType
    data: pd.Series
    signal: Optional[str] = None
    value: Optional[float] = None
    metadata: Optional[Dict] = None


@dataclass
class SupportResistance:
    """Niveles de soporte y resistencia."""
    support_levels: List[float]
    resistance_levels: List[float]
    strength: Dict[str, float]  # Fuerza de cada nivel


class TechnicalAnalyzer:
    """
    Analizador técnico completo.
    Implementa todos los indicadores de la Unidad 4.
    """
    
    def __init__(self, df: pd.DataFrame):
        """
        Inicializar con DataFrame de precios.
        
        Args:
            df: DataFrame con columnas ['Open', 'High', 'Low', 'Close', 'Volume']
        """
        self.df = df.copy()
        self.indicators: Dict[str, IndicatorResult] = {}
        
    # ============================================================================
    # 1. MEDIAS MÓVILES
    # ============================================================================
    
    def calculate_sma(self, period: int = 20) -> IndicatorResult:
        """
        Media Móvil Simple (SMA).
        
        Args:
            period: Período de la media (ej: 10, 20, 50, 100, 200)
            
        Returns:
            IndicatorResult con datos SMA
        """
        close_prices = self.df['Close']
        sma = close_prices.rolling(window=period).mean()
        
        # Señal de cruce
        signal = None
        if len(sma) > 1:
            if close_prices.iloc[-1] > sma.iloc[-1] and close_prices.iloc[-2] <= sma.iloc[-2]:
                signal = "BUY"
            elif close_prices.iloc[-1] < sma.iloc[-1] and close_prices.iloc[-2] >= sma.iloc[-2]:
                signal = "SELL"
        
        result = IndicatorResult(
            name=f"SMA_{period}",
            type=IndicatorType.TREND,
            data=sma,
            signal=signal,
            value=sma.iloc[-1] if not pd.isna(sma.iloc[-1]) else None,
            metadata={"period": period}
        )
        
        self.indicators[result.name] = result
        return result
    
    def calculate_ema(self, period: int = 20) -> IndicatorResult:
        """
        Media Móvil Exponencial (EMA).
        
        Args:
            period: Período de la media
            
        Returns:
            IndicatorResult con datos EMA
        """
        close_prices = self.df['Close']
        ema = close_prices.ewm(span=period, adjust=False).mean()
        
        # Señal de cruce
        signal = None
        if len(ema) > 1:
            if close_prices.iloc[-1] > ema.iloc[-1] and close_prices.iloc[-2] <= ema.iloc[-2]:
                signal = "BUY"
            elif close_prices.iloc[-1] < ema.iloc[-1] and close_prices.iloc[-2] >= ema.iloc[-2]:
                signal = "SELL"
        
        result = IndicatorResult(
            name=f"EMA_{period}",
            type=IndicatorType.TREND,
            data=ema,
            signal=signal,
            value=ema.iloc[-1] if not pd.isna(ema.iloc[-1]) else None,
            metadata={"period": period}
        )
        
        self.indicators[result.name] = result
        return result
    
    def calculate_golden_death_cross(self, fast_period: int = 50, slow_period: int = 200) -> Dict:
        """
        Golden Cross (EMA50 > EMA200) y Death Cross (EMA50 < EMA200).
        
        Args:
            fast_period: Período rápido (ej: 50)
            slow_period: Período lento (ej: 200)
            
        Returns:
            Dict con señales y datos
        """
        ema_fast = self.calculate_ema(fast_period)
        ema_slow = self.calculate_ema(slow_period)
        
        fast_values = ema_fast.data
        slow_values = ema_slow.data
        
        # Detectar cruces
        cross_events = []
        for i in range(1, len(fast_values)):
            if pd.isna(fast_values.iloc[i]) or pd.isna(slow_values.iloc[i]):
                continue
                
            prev_fast = fast_values.iloc[i-1]
            prev_slow = slow_values.iloc[i-1]
            curr_fast = fast_values.iloc[i]
            curr_slow = slow_values.iloc[i]
            
            # Golden Cross (cruce alcista)
            if prev_fast <= prev_slow and curr_fast > curr_slow:
                cross_events.append({
                    'date': self.df.index[i],
                    'type': 'GOLDEN_CROSS',
                    'price': self.df['Close'].iloc[i]
                })
            
            # Death Cross (cruce bajista)
            elif prev_fast >= prev_slow and curr_fast < curr_slow:
                cross_events.append({
                    'date': self.df.index[i],
                    'type': 'DEATH_CROSS',
                    'price': self.df['Close'].iloc[i]
                })
        
        # Señal actual
        current_signal = None
        if len(fast_values) > 0 and len(slow_values) > 0:
            if fast_values.iloc[-1] > slow_values.iloc[-1]:
                current_signal = "BULLISH"
            else:
                current_signal = "BEARISH"
        
        return {
            'fast_period': fast_period,
            'slow_period': slow_period,
            'fast_value': fast_values.iloc[-1] if not pd.isna(fast_values.iloc[-1]) else None,
            'slow_value': slow_values.iloc[-1] if not pd.isna(slow_values.iloc[-1]) else None,
            'current_signal': current_signal,
            'cross_events': cross_events[-5:],  # Últimos 5 cruces
            'all_fast': fast_values.tolist(),
            'all_slow': slow_values.tolist()
        }
    
    # ============================================================================
    # 2. OSCILADORES DE MOMENTUM
    # ============================================================================
    
    def calculate_rsi(self, period: int = 14) -> IndicatorResult:
        """
        Índice de Fuerza Relativa (RSI).
        
        Args:
            period: Período del RSI (default 14)
            
        Returns:
            IndicatorResult con datos RSI
        """
        close_prices = self.df['Close']
        
        # Calcular cambios
        delta = close_prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        # Calcular RS y RSI
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        # Señales
        signal = None
        current_rsi = rsi.iloc[-1] if not pd.isna(rsi.iloc[-1]) else None
        
        if current_rsi is not None:
            if current_rsi < 30:
                signal = "OVERSOLD"
            elif current_rsi > 70:
                signal = "OVERBOUGHT"
        
        result = IndicatorResult(
            name=f"RSI_{period}",
            type=IndicatorType.MOMENTUM,
            data=rsi,
            signal=signal,
            value=current_rsi,
            metadata={
                "period": period,
                "oversold_level": 30,
                "overbought_level": 70
            }
        )
        
        self.indicators[result.name] = result
        return result
    
    def calculate_macd(self, fast_period: int = 12, slow_period: int = 26, 
                      signal_period: int = 9) -> Dict:
        """
        MACD (Moving Average Convergence Divergence).
        
        Args:
            fast_period: Período rápido EMA
            slow_period: Período lento EMA
            signal_period: Período de la señal
            
        Returns:
            Dict con MACD, señal e histograma
        """
        close_prices = self.df['Close']
        
        # Calcular EMAs
        ema_fast = close_prices.ewm(span=fast_period, adjust=False).mean()
        ema_slow = close_prices.ewm(span=slow_period, adjust=False).mean()
        
        # MACD línea
        macd_line = ema_fast - ema_slow
        
        # Línea de señal
        signal_line = macd_line.ewm(span=signal_period, adjust=False).mean()
        
        # Histograma
        histogram = macd_line - signal_line
        
        # Señales de cruce
        signals = []
        for i in range(1, len(macd_line)):
            if pd.isna(macd_line.iloc[i]) or pd.isna(signal_line.iloc[i]):
                continue
                
            prev_macd = macd_line.iloc[i-1]
            prev_signal = signal_line.iloc[i-1]
            curr_macd = macd_line.iloc[i]
            curr_signal = signal_line.iloc[i]
            
            # Cruce alcista
            if prev_macd <= prev_signal and curr_macd > curr_signal:
                signals.append({
                    'date': self.df.index[i],
                    'type': 'BULLISH_CROSS',
                    'price': self.df['Close'].iloc[i]
                })
            
            # Cruce bajista
            elif prev_macd >= prev_signal and curr_macd < curr_signal:
                signals.append({
                    'date': self.df.index[i],
                    'type': 'BEARISH_CROSS',
                    'price': self.df['Close'].iloc[i]
                })
        
        # Señal actual
        current_signal = None
        if len(macd_line) > 0 and len(signal_line) > 0:
            if macd_line.iloc[-1] > signal_line.iloc[-1]:
                current_signal = "BULLISH"
            else:
                current_signal = "BEARISH"
        
        return {
            'macd_line': macd_line.tolist(),
            'signal_line': signal_line.tolist(),
            'histogram': histogram.tolist(),
            'current_values': {
                'macd': macd_line.iloc[-1] if not pd.isna(macd_line.iloc[-1]) else None,
                'signal': signal_line.iloc[-1] if not pd.isna(signal_line.iloc[-1]) else None,
                'histogram': histogram.iloc[-1] if not pd.isna(histogram.iloc[-1]) else None
            },
            'signals': signals[-10:],  # Últimas 10 señales
            'current_signal': current_signal,
            'parameters': {
                'fast_period': fast_period,
                'slow_period': slow_period,
                'signal_period': signal_period
            }
        }
    
    # ============================================================================
    # 3. INDICADORES DE VOLATILIDAD
    # ============================================================================
    
    def calculate_bollinger_bands(self, period: int = 20, 
                                 num_std: float = 2.0) -> Dict:
        """
        Bandas de Bollinger.
        
        Args:
            period: Período para la SMA
            num_std: Número de desviaciones estándar
            
        Returns:
            Dict con bandas superior, media e inferior
        """
        close_prices = self.df['Close']
        
        # Banda media (SMA)
        middle_band = close_prices.rolling(window=period).mean()
        
        # Desviación estándar
        std = close_prices.rolling(window=period).std()
        
        # Bandas superior e inferior
        upper_band = middle_band + (std * num_std)
        lower_band = middle_band - (std * num_std)
        
        # Ancho de bandas (Bandwidth)
        bandwidth = (upper_band - lower_band) / middle_band * 100
        
        # %B (posición del precio dentro de las bandas)
        percent_b = (close_prices - lower_band) / (upper_band - lower_band) * 100
        
        # Señales
        signals = []
        for i in range(len(close_prices)):
            if pd.isna(upper_band.iloc[i]) or pd.isna(lower_band.iloc[i]):
                continue
            
            price = close_prices.iloc[i]
            upper = upper_band.iloc[i]
            lower = lower_band.iloc[i]
            
            if price >= upper:
                signals.append({
                    'date': self.df.index[i],
                    'type': 'UPPER_BAND_TOUCH',
                    'price': price
                })
            elif price <= lower:
                signals.append({
                    'date': self.df.index[i],
                    'type': 'LOWER_BAND_TOUCH',
                    'price': price
                })
        
        return {
            'upper_band': upper_band.tolist(),
            'middle_band': middle_band.tolist(),
            'lower_band': lower_band.tolist(),
            'bandwidth': bandwidth.tolist(),
            'percent_b': percent_b.tolist(),
            'current_values': {
                'upper': upper_band.iloc[-1] if not pd.isna(upper_band.iloc[-1]) else None,
                'middle': middle_band.iloc[-1] if not pd.isna(middle_band.iloc[-1]) else None,
                'lower': lower_band.iloc[-1] if not pd.isna(lower_band.iloc[-1]) else None,
                'percent_b': percent_b.iloc[-1] if not pd.isna(percent_b.iloc[-1]) else None,
                'bandwidth': bandwidth.iloc[-1] if not pd.isna(bandwidth.iloc[-1]) else None
            },
            'signals': signals[-10:],
            'parameters': {
                'period': period,
                'num_std': num_std
            }
        }
    
    # ============================================================================
    # 4. FIBONACCI
    # ============================================================================
    
    def calculate_fibonacci_retracement(self) -> Dict:
        """
        Niveles de retroceso de Fibonacci.
        
        Returns:
            Dict con niveles de Fibonacci
        """
        if len(self.df) < 2:
            return {}
        
        # Encontrar máximo y mínimo reciente
        recent_period = min(60, len(self.df))  # Últimos 60 períodos
        recent_data = self.df['Close'][-recent_period:]
        
        high_price = recent_data.max()
        low_price = recent_data.min()
        price_range = high_price - low_price
        
        # Niveles de Fibonacci estándar
        fibonacci_levels = {
            '0.0': high_price,
            '0.236': high_price - (price_range * 0.236),
            '0.382': high_price - (price_range * 0.382),
            '0.5': high_price - (price_range * 0.5),
            '0.618': high_price - (price_range * 0.618),
            '0.786': high_price - (price_range * 0.786),
            '1.0': low_price,
            '1.272': low_price - (price_range * 0.272),  # Extensión
            '1.618': low_price - (price_range * 0.618)   # Extensión
        }
        
        # Precio actual
        current_price = self.df['Close'].iloc[-1]
        
        # Encontrar niveles de soporte/resistencia más cercanos
        closest_support = None
        closest_resistance = None
        
        sorted_levels = sorted(fibonacci_levels.items(), key=lambda x: x[1], reverse=True)
        
        for i, (level_name, level_price) in enumerate(sorted_levels):
            if current_price >= level_price:
                if i > 0:
                    closest_resistance = sorted_levels[i-1]  # Nivel superior
                if i < len(sorted_levels) - 1:
                    closest_support = sorted_levels[i+1]     # Nivel inferior
                break
        
        return {
            'high_price': high_price,
            'low_price': low_price,
            'price_range': price_range,
            'levels': fibonacci_levels,
            'current_price': current_price,
            'closest_levels': {
                'support': {
                    'level': closest_support[0] if closest_support else None,
                    'price': closest_support[1] if closest_support else None,
                    'distance_pct': ((current_price - closest_support[1]) / current_price * 100) 
                                    if closest_support else None
                } if closest_support else None,
                'resistance': {
                    'level': closest_resistance[0] if closest_resistance else None,
                    'price': closest_resistance[1] if closest_resistance else None,
                    'distance_pct': ((closest_resistance[1] - current_price) / current_price * 100) 
                                    if closest_resistance else None
                } if closest_resistance else None
            },
            'metadata': {
                'recent_period': recent_period,
                'calculation_date': self.df.index[-1]
            }
        }
    
    # ============================================================================
    # 5. SOPORTES Y RESISTENCIAS
    # ============================================================================
    
    def calculate_support_resistance(self, window: int = 20, 
                                   threshold: float = 0.02) -> SupportResistance:
        """
        Identificar niveles de soporte y resistencia usando pivotes.
        
        Args:
            window: Ventana para identificar máximos/mínimos locales
            threshold: Umbral para considerar nivel significativo
            
        Returns:
            SupportResistance con niveles identificados
        """
        high_prices = self.df['High']
        low_prices = self.df['Low']
        
        # Encontrar máximos locales (resistencias)
        resistance_levels = []
        for i in range(window, len(high_prices) - window):
            window_highs = high_prices[i-window:i+window+1]
            if high_prices.iloc[i] == window_highs.max():
                resistance_levels.append(high_prices.iloc[i])
        
        # Encontrar mínimos locales (soportes)
        support_levels = []
        for i in range(window, len(low_prices) - window):
            window_lows = low_prices[i-window:i+window+1]
            if low_prices.iloc[i] == window_lows.min():
                support_levels.append(low_prices.iloc[i])
        
        # Agrupar niveles cercanos (dentro del threshold)
        def cluster_levels(levels, threshold_pct):
            if not levels:
                return []
            
            levels = sorted(levels)
            clusters = []
            current_cluster = [levels[0]]
            
            for price in levels[1:]:
                if abs(price - current_cluster[-1]) / current_cluster[-1] <= threshold_pct:
                    current_cluster.append(price)
                else:
                    clusters.append(current_cluster)
                    current_cluster = [price]
            
            clusters.append(current_cluster)
            
            # Calcular nivel representativo (media ponderada)
            representative_levels = []
            for cluster in clusters:
                if len(cluster) > 1:
                    # Ponderar por frecuencia
                    cluster_price = np.mean(cluster)
                else:
                    cluster_price = cluster[0]
                representative_levels.append(cluster_price)
            
            return representative_levels
        
        clustered_supports = cluster_levels(support_levels, threshold)
        clustered_resistances = cluster_levels(resistance_levels, threshold)
        
        # Calcular fuerza de cada nivel (basado en toques)
        def calculate_strength(levels, prices, is_support=True):
            strength = {}
            for level in levels:
                touches = 0
                for price in prices:
                    if abs(price - level) / level <= threshold:
                        touches += 1
                strength[str(round(level, 2))] = touches / len(prices) * 100
            return strength
        
        support_strength = calculate_strength(clustered_supports, low_prices, True)
        resistance_strength = calculate_strength(clustered_resistances, high_prices, False)
        
        return SupportResistance(
            support_levels=clustered_supports,
            resistance_levels=clustered_resistances,
            strength={
                'supports': support_strength,
                'resistances': resistance_strength
            }
        )
    
    # ============================================================================
    # 6. ANÁLISIS DE VELAS JAPONESAS
    # ============================================================================
    
    def analyze_candlestick_patterns(self) -> List[Dict]:
        """
        Identificar patrones de velas japonesas.
        
        Returns:
            Lista de patrones encontrados
        """
        patterns = []
        
        # Requerimos datos OHLC
        if not all(col in self.df.columns for col in ['Open', 'High', 'Low', 'Close']):
            return patterns
        
        # Convertir a numpy arrays para TA-Lib
        open_prices = self.df['Open'].values
        high_prices = self.df['High'].values
        low_prices = self.df['Low'].values
        close_prices = self.df['Close'].values
        
        # Lista de patrones a detectar
        pattern_functions = [
            ('DOJI', self._is_doji),
            ('HAMMER', self._is_hammer),
            ('SHOOTING_STAR', self._is_shooting_star),
            ('ENGULFING_BULLISH', self._is_bullish_engulfing),
            ('ENGULFING_BEARISH', self._is_bearish_engulfing),
            ('MORNING_STAR', self._is_morning_star),
            ('EVENING_STAR', self._is_evening_star)
        ]
        
        # Buscar patrones en las últimas 5 velas
        lookback = min(5, len(self.df))
        
        for i in range(len(self.df) - lookback, len(self.df)):
            for pattern_name, pattern_func in pattern_functions:
                if pattern_func(i):
                    patterns.append({
                        'date': self.df.index[i],
                        'pattern': pattern_name,
                        'price': close_prices[i],
                        'description': self._get_pattern_description(pattern_name)
                    })
        
        return patterns
    
    def _is_doji(self, index: int, doji_threshold: float = 0.1) -> bool:
        """Detectar vela Doji."""
        if index >= len(self.df):
            return False
        
        open_price = self.df['Open'].iloc[index]
        close_price = self.df['Close'].iloc[index]
        high_price = self.df['High'].iloc[index]
        low_price = self.df['Low'].iloc[index]
        
        body_size = abs(close_price - open_price)
        total_range = high_price - low_price
        
        if total_range == 0:
            return False
        
        # Doji si el cuerpo es muy pequeño relativo al rango
        return (body_size / total_range) <= doji_threshold
    
    def _is_hammer(self, index: int) -> bool:
        """Detectar vela Martillo."""
        if index >= len(self.df):
            return False
        
        open_price = self.df['Open'].iloc[index]
        close_price = self.df['Close'].iloc[index]
        high_price = self.df['High'].iloc[index]
        low_price = self.df['Low'].iloc[index]
        
        body_size = abs(close_price - open_price)
        total_range = high_price - low_price
        
        if total_range == 0:
            return False
        
        lower_shadow = min(open_price, close_price) - low_price
        upper_shadow = high_price - max(open_price, close_price)
        
        # Martillo: sombra inferior larga, cuerpo pequeño, sombra superior pequeña
        return (lower_shadow > 2 * body_size and 
                upper_shadow < body_size * 0.3 and
                body_size < total_range * 0.3)
    
    def _is_shooting_star(self, index: int) -> bool:
        """Detectar vela Estrella Fugaz."""
        if index >= len(self.df):
            return False
        
        open_price = self.df['Open'].iloc[index]
        close_price = self.df['Close'].iloc[index]
        high_price = self.df['High'].iloc[index]
        low_price = self.df['Low'].iloc[index]
        
        body_size = abs(close_price - open_price)
        total_range = high_price - low_price
        
        if total_range == 0:
            return False
        
        lower_shadow = min(open_price, close_price) - low_price
        upper_shadow = high_price - max(open_price, close_price)
        
        # Estrella fugaz: sombra superior larga, cuerpo pequeño, sombra inferior pequeña
        return (upper_shadow > 2 * body_size and 
                lower_shadow < body_size * 0.3 and
                body_size < total_range * 0.3)
    
    def _is_bullish_engulfing(self, index: int) -> bool:
        """Detectar patrón Engulfing Alcista."""
        if index < 1 or index >= len(self.df):
            return False
        
        prev_open = self.df['Open'].iloc[index-1]
        prev_close = self.df['Close'].iloc[index-1]
        curr_open = self.df['Open'].iloc[index]
        curr_close = self.df['Close'].iloc[index]
        
        # Vela anterior bajista
        is_prev_bearish = prev_close < prev_open
        
        # Vela actual alcista que engulle a la anterior
        return (is_prev_bearish and
                curr_close > curr_open and
                curr_open < prev_close and
                curr_close > prev_open)
    
    def _is_bearish_engulfing(self, index: int) -> bool:
        """Detectar patrón Engulfing Bajista."""
        if index < 1 or index >= len(self.df):
            return False
        
        prev_open = self.df['Open'].iloc[index-1]
        prev_close = self.df['Close'].iloc[index-1]
        curr_open = self.df['Open'].iloc[index]
        curr_close = self.df['Close'].iloc[index]
        
        # Vela anterior alcista
        is_prev_bullish = prev_close > prev_open
        
        # Vela actual bajista que engulle a la anterior
        return (is_prev_bullish and
                curr_close < curr_open and
                curr_open > prev_close and
                curr_close < prev_open)
    
    def _is_morning_star(self, index: int) -> bool:
        """Detectar patrón Estrella de la Mañana."""
        if index < 2 or index >= len(self.df):
            return False
        
        # Tres velas: bajista grande, pequeña (gap), alcista grande
        first_close = self.df['Close'].iloc[index-2]
        second_open = self.df['Open'].iloc[index-1]
        second_close = self.df['Close'].iloc[index-1]
        third_open = self.df['Open'].iloc[index]
        
        # Primera vela bajista grande
        is_first_bearish = self.df['Close'].iloc[index-2] < self.df['Open'].iloc[index-2]
        first_body = abs(self.df['Close'].iloc[index-2] - self.df['Open'].iloc[index-2])
        
        # Segunda vela pequeña con gap
        second_body = abs(second_close - second_open)
        has_gap_down = second_open < first_close
        
        # Tercera vela alcista grande que cierra en la primera vela
        is_third_bullish = self.df['Close'].iloc[index] > self.df['Open'].iloc[index]
        third_close = self.df['Close'].iloc[index]
        
        return (is_first_bearish and
                second_body < first_body * 0.5 and
                has_gap_down and
                is_third_bullish and
                third_close > (self.df['Open'].iloc[index-2] + self.df['Close'].iloc[index-2]) / 2)
    
    def _is_evening_star(self, index: int) -> bool:
        """Detectar patrón Estrella de la Tarde."""
        if index < 2 or index >= len(self.df):
            return False
        
        # Tres velas: alcista grande, pequeña (gap), bajista grande
        first_close = self.df['Close'].iloc[index-2]
        second_open = self.df['Open'].iloc[index-1]
        second_close = self.df['Close'].iloc[index-1]
        third_open = self.df['Open'].iloc[index]
        
        # Primera vela alcista grande
        is_first_bullish = self.df['Close'].iloc[index-2] > self.df['Open'].iloc[index-2]
        first_body = abs(self.df['Close'].iloc[index-2] - self.df['Open'].iloc[index-2])
        
        # Segunda vela pequeña con gap
        second_body = abs(second_close - second_open)
        has_gap_up = second_open > first_close
        
        # Tercera vela bajista grande que cierra en la primera vela
        is_third_bearish = self.df['Close'].iloc[index] < self.df['Open'].iloc[index]
        third_close = self.df['Close'].iloc[index]
        
        return (is_first_bullish and
                second_body < first_body * 0.5 and
                has_gap_up and
                is_third_bearish and
                third_close < (self.df['Open'].iloc[index-2] + self.df['Close'].iloc[index-2]) / 2)
    
    def _get_pattern_description(self, pattern_name: str) -> str:
        """Obtener descripción del patrón."""
        descriptions = {
            'DOJI': 'Indecisión en el mercado. Posible cambio de tendencia.',
            'HAMMER': 'Posible reversión alcista después de una tendencia bajista.',
            'SHOOTING_STAR': 'Posible reversión bajista después de una tendencia alcista.',
            'ENGULFING_BULLISH': 'Fuerte señal alcista de reversión.',
            'ENGULFING_BEARISH': 'Fuerte señal bajista de reversión.',
            'MORNING_STAR': 'Fuerte patrón de reversión alcista de tres velas.',
            'EVENING_STAR': 'Fuerte patrón de reversión bajista de tres velas.'
        }
        return descriptions.get(pattern_name, 'Patrón no identificado')
    
    # ============================================================================
    # 7. ANÁLISIS COMPLETO
    # ============================================================================
    
    def comprehensive_analysis(self) -> Dict:
        """
        Análisis técnico completo con todos los indicadores.
        
        Returns:
            Dict con todos los análisis
        """
        analysis = {
            'summary': {},
            'trend_indicators': {},
            'momentum_indicators': {},
            'volatility_indicators': {},
            'support_resistance': {},
            'candlestick_patterns': [],
            'signals': []
        }
        
        try:
            # 1. Medias Móviles
            sma_20 = self.calculate_sma(20)
            sma_50 = self.calculate_sma(50)
            sma_200 = self.calculate_sma(200)
            ema_20 = self.calculate_ema(20)
            
            analysis['trend_indicators']['sma'] = {
                'sma_20': sma_20.value,
                'sma_50': sma_50.value,
                'sma_200': sma_200.value,
                'ema_20': ema_20.value
            }
            
            # 2. Golden/Death Cross
            cross_analysis = self.calculate_golden_death_cross(50, 200)
            analysis['trend_indicators']['cross'] = cross_analysis
            
            # 3. RSI
            rsi = self.calculate_rsi(14)
            analysis['momentum_indicators']['rsi'] = {
                'value': rsi.value,
                'signal': rsi.signal,
                'levels': {'oversold': 30, 'overbought': 70}
            }
            
            # 4. MACD
            macd = self.calculate_macd()
            analysis['momentum_indicators']['macd'] = macd
            
            # 5. Bandas de Bollinger
            bollinger = self.calculate_bollinger_bands()
            analysis['volatility_indicators']['bollinger'] = bollinger
            
            # 6. Fibonacci
            fibonacci = self.calculate_fibonacci_retracement()
            analysis['support_resistance']['fibonacci'] = fibonacci
            
            # 7. Soportes y Resistencias
            sr = self.calculate_support_resistance()
            analysis['support_resistance']['levels'] = {
                'supports': sr.support_levels[-5:],  # Últimos 5 soportes
                'resistances': sr.resistance_levels[-5:],  # Últimas 5 resistencias
                'strength': sr.strength
            }
            
            # 8. Patrones de velas
            patterns = self.analyze_candlestick_patterns()
            analysis['candlestick_patterns'] = patterns
            
            # 9. Generar señales consolidadas
            signals = self._generate_signals(analysis)
            analysis['signals'] = signals
            
            # 10. Resumen ejecutivo
            analysis['summary'] = self._generate_summary(analysis)
            
        except Exception as e:
            analysis['error'] = str(e)
        
        return analysis
    
    def _generate_signals(self, analysis: Dict) -> List[Dict]:
        """Generar señales de trading basadas en múltiples indicadores."""
        signals = []
        current_price = self.df['Close'].iloc[-1]
        
        # Señal de RSI
        rsi_value = analysis['momentum_indicators']['rsi']['value']
        if rsi_value is not None:
            if rsi_value < 30:
                signals.append({
                    'indicator': 'RSI',
                    'signal': 'BUY',
                    'strength': 'STRONG',
                    'reason': f'RSI en {rsi_value:.1f} (sobreventa)'
                })
            elif rsi_value > 70:
                signals.append({
                    'indicator': 'RSI',
                    'signal': 'SELL',
                    'strength': 'STRONG',
                    'reason': f'RSI en {rsi_value:.1f} (sobrecompra)'
                })
        
        # Señal de MACD
        macd_signal = analysis['momentum_indicators']['macd']['current_signal']
        if macd_signal == 'BULLISH':
            signals.append({
                'indicator': 'MACD',
                'signal': 'BUY',
                'strength': 'MODERATE',
                'reason': 'MACD cruce alcista'
            })
        elif macd_signal == 'BEARISH':
            signals.append({
                'indicator': 'MACD',
                'signal': 'SELL',
                'strength': 'MODERATE',
                'reason': 'MACD cruce bajista'
            })
        
        # Señal de Medias Móviles
        cross_signal = analysis['trend_indicators']['cross']['current_signal']
        if cross_signal == 'BULLISH':
            signals.append({
                'indicator': 'GOLDEN_CROSS',
                'signal': 'BUY',
                'strength': 'STRONG',
                'reason': 'Golden Cross (EMA50 > EMA200)'
            })
        elif cross_signal == 'BEARISH':
            signals.append({
                'indicator': 'DEATH_CROSS',
                'signal': 'SELL',
                'strength': 'STRONG',
                'reason': 'Death Cross (EMA50 < EMA200)'
            })
        
        # Señal de Bandas de Bollinger
        bollinger = analysis['volatility_indicators']['bollinger']
        percent_b = bollinger['current_values']['percent_b']
        if percent_b is not None:
            if percent_b > 100:
                signals.append({
                    'indicator': 'BOLLINGER',
                    'signal': 'SELL',
                    'strength': 'WEAK',
                    'reason': f'Precio sobre banda superior (%B: {percent_b:.1f})'
                })
            elif percent_b < 0:
                signals.append({
                    'indicator': 'BOLLINGER',
                    'signal': 'BUY',
                    'strength': 'WEAK',
                    'reason': f'Precio bajo banda inferior (%B: {percent_b:.1f})'
                })
        
        # Señal de Patrones de Velas
        patterns = analysis['candlestick_patterns']
        for pattern in patterns[-2:]:  # Últimos 2 patrones
            pattern_type = pattern['pattern']
            if pattern_type in ['HAMMER', 'ENGULFING_BULLISH', 'MORNING_STAR']:
                signals.append({
                    'indicator': 'CANDLESTICK',
                    'signal': 'BUY',
                    'strength': 'MODERATE',
                    'reason': f'Patrón {pattern_type} detectado'
                })
            elif pattern_type in ['SHOOTING_STAR', 'ENGULFING_BEARISH', 'EVENING_STAR']:
                signals.append({
                    'indicator': 'CANDLESTICK',
                    'signal': 'SELL',
                    'strength': 'MODERATE',
                    'reason': f'Patrón {pattern_type} detectado'
                })
        
        # Consolidar señales
        buy_signals = [s for s in signals if s['signal'] == 'BUY']
        sell_signals = [s for s in signals if s['signal'] == 'SELL']
        
        # Señal final consolidada
        if len(buy_signals) > len(sell_signals):
            final_signal = 'BUY'
            confidence = len(buy_signals) / (len(buy_signals) + len(sell_signals)) * 100
        elif len(sell_signals) > len(buy_signals):
            final_signal = 'SELL'
            confidence = len(sell_signals) / (len(buy_signals) + len(sell_signals)) * 100
        else:
            final_signal = 'NEUTRAL'
            confidence = 50
        
        signals.append({
            'indicator': 'CONSOLIDATED',
            'signal': final_signal,
            'strength': 'STRONG' if confidence > 70 else 'MODERATE' if confidence > 60 else 'WEAK',
            'reason': f'Consenso: {len(buy_signals)} señales BUY vs {len(sell_signals)} SELL',
            'confidence': round(confidence, 1)
        })
        
        return signals
    
    def _generate_summary(self, analysis: Dict) -> Dict:
        """Generar resumen ejecutivo del análisis."""
        current_price = self.df['Close'].iloc[-1]
        
        # Tendencia general
        trend = "NEUTRAL"
        sma_20 = analysis['trend_indicators']['sma']['sma_20']
        sma_50 = analysis['trend_indicators']['sma']['sma_50']
        
        if sma_20 is not None and sma_50 is not None:
            if current_price > sma_20 > sma_50:
                trend = "FUERTE ALCISTA"
            elif current_price > sma_20 and sma_20 > sma_50:
                trend = "ALCISTA"
            elif current_price < sma_20 < sma_50:
                trend = "FUERTE BAJISTA"
            elif current_price < sma_20 and sma_20 < sma_50:
                trend = "BAJISTA"
        
        # Momentum
        rsi_value = analysis['momentum_indicators']['rsi']['value']
        momentum = "NEUTRAL"
        if rsi_value is not None:
            if rsi_value < 30:
                momentum = "SOBREVENTA"
            elif rsi_value > 70:
                momentum = "SOBRECOMPRA"
            elif rsi_value > 50:
                momentum = "ALCISTA"
            else:
                momentum = "BAJISTA"
        
        # Volatilidad
        bollinger_bandwidth = analysis['volatility_indicators']['bollinger']['current_values']['bandwidth']
        volatility = "NORMAL"
        if bollinger_bandwidth is not None:
            if bollinger_bandwidth > 15:
                volatility = "ALTA"
            elif bollinger_bandwidth < 5:
                volatility = "BAJA"
        
        # Señal consolidada
        consolidated_signal = next((s for s in analysis['signals'] if s['indicator'] == 'CONSOLIDATED'), None)
        
        return {
            'current_price': current_price,
            'trend': trend,
            'momentum': momentum,
            'volatility': volatility,
            'recommendation': consolidated_signal['signal'] if consolidated_signal else 'NEUTRAL',
            'confidence': consolidated_signal['confidence'] if consolidated_signal else 50,
            'key_levels': {
                'nearest_support': analysis['support_resistance']['levels']['supports'][-1] 
                                  if analysis['support_resistance']['levels']['supports'] else None,
                'nearest_resistance': analysis['support_resistance']['levels']['resistances'][-1] 
                                     if analysis['support_resistance']['levels']['resistances'] else None,
                'fibonacci_level': analysis['support_resistance']['fibonacci']['closest_levels']
            },
            'timestamp': self.df.index[-1]
        }
