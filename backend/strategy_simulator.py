"""
backend/strategy_simulator.py - Simulador de estrategias (Unidad 2)
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass
from enum import Enum


class StrategyType(Enum):
    """Tipos de estrategias disponibles."""
    BUY_HOLD = "buy_hold"
    DCA = "dollar_cost_averaging"
    MOMENTUM = "momentum"
    CONTRARIAN = "contrarian"


@dataclass
class StrategyResult:
    """Resultados de una simulación de estrategia."""
    strategy_name: str
    initial_investment: float
    final_value: float
    total_return: float  # En porcentaje
    total_return_abs: float  # En valor absoluto
    cagr: float  # Tasa anualizada compuesta
    max_drawdown: float  # Pérdida máxima en porcentaje
    volatility: float  # Volatilidad anualizada
    sharpe_ratio: Optional[float] = None
    sortino_ratio: Optional[float] = None
    trades_count: int = 0
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    

class StrategySimulator:
    """
    Simulador de estrategias de inversión.
    Implementa funcionalidades de la Unidad 2 del temario.
    """
    
    def __init__(self, risk_free_rate: float = 0.02):
        """
        Inicializar simulador.
        
        Args:
            risk_free_rate: Tasa libre de riesgo anualizada (para ratios)
        """
        self.risk_free_rate = risk_free_rate
    
    def buy_and_hold(self, df: pd.DataFrame, initial_investment: float = 10000,
                    start_date: Optional[str] = None, 
                    end_date: Optional[str] = None) -> StrategyResult:
        """
        Simular estrategia Buy & Hold.
        
        Args:
            df: DataFrame con datos históricos (debe tener columna 'Close')
            initial_investment: Inversión inicial en dólares
            start_date: Fecha de inicio (opcional, formato 'YYYY-MM-DD')
            end_date: Fecha de fin (opcional, formato 'YYYY-MM-DD')
            
        Returns:
            StrategyResult con resultados de la simulación
        """
        # Filtrar por fechas si se especifican
        df_filtered = self._filter_by_dates(df, start_date, end_date)
        
        if len(df_filtered) < 2:
            raise ValueError("Se necesitan al menos 2 puntos de datos para simulación")
        
        # Extraer datos necesarios
        start_price = df_filtered['Close'].iloc[0]
        end_price = df_filtered['Close'].iloc[-1]
        
        # Calcular resultados básicos
        shares = initial_investment / start_price
        final_value = shares * end_price
        total_return_abs = final_value - initial_investment
        total_return_pct = (total_return_abs / initial_investment) * 100
        
        # Calcular CAGR (Compound Annual Growth Rate)
        days = (df_filtered.index[-1] - df_filtered.index[0]).days
        years = days / 365.25 if days > 0 else 1
        cagr = ((final_value / initial_investment) ** (1 / years) - 1) * 100
        
        # Calcular drawdown máximo
        cumulative_returns = (df_filtered['Close'] / start_price) * initial_investment
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        max_drawdown = drawdown.min() * 100  # En porcentaje
        
        # Calcular volatilidad (usando returns diarios)
        if 'Returns' in df_filtered.columns:
            returns = df_filtered['Returns'].dropna()
            daily_vol = returns.std()
            annual_vol = daily_vol * np.sqrt(252) * 100  # En porcentaje anualizado
        else:
            annual_vol = 0
        
        # Calcular Sharpe Ratio
        if annual_vol > 0:
            sharpe = (cagr/100 - self.risk_free_rate) / (annual_vol/100)
        else:
            sharpe = None
        
        return StrategyResult(
            strategy_name="Buy & Hold",
            initial_investment=initial_investment,
            final_value=round(final_value, 2),
            total_return=round(total_return_pct, 2),
            total_return_abs=round(total_return_abs, 2),
            cagr=round(cagr, 2),
            max_drawdown=round(max_drawdown, 2),
            volatility=round(annual_vol, 2),
            sharpe_ratio=round(sharpe, 2) if sharpe else None,
            start_date=df_filtered.index[0],
            end_date=df_filtered.index[-1]
        )
    
    def dollar_cost_averaging(self, df: pd.DataFrame, 
                            monthly_investment: float = 1000,
                            investment_day: int = 1,
                            start_date: Optional[str] = None,
                            end_date: Optional[str] = None) -> StrategyResult:
        """
        Simular estrategia Dollar Cost Averaging (DCA).
        
        Args:
            df: DataFrame con datos históricos
            monthly_investment: Inversión mensual en dólares
            investment_day: Día del mes para invertir (1-28)
            start_date: Fecha de inicio
            end_date: Fecha de fin
            
        Returns:
            StrategyResult con resultados de DCA
        """
        df_filtered = self._filter_by_dates(df, start_date, end_date)
        
        if len(df_filtered) < 30:  # Necesitamos al menos un mes de datos
            raise ValueError("Se necesitan al menos 30 días de datos para DCA")
        
        # Crear serie de precios diarios
        prices = df_filtered['Close']
        
        # Generar fechas de inversión (día específico de cada mes)
        investment_dates = []
        current_date = df_filtered.index[0]
        end = df_filtered.index[-1]
        
        while current_date <= end:
            # Ajustar día del mes
            try:
                investment_date = current_date.replace(day=investment_day)
                if investment_date > end:
                    break
                if investment_date in prices.index:
                    investment_dates.append(investment_date)
                elif (investment_date + timedelta(days=1)) in prices.index:
                    investment_dates.append(investment_date + timedelta(days=1))
            except ValueError:
                # Si el día no existe en el mes (ej: 31), usar último día
                last_day = (current_date + timedelta(days=32)).replace(day=1) - timedelta(days=1)
                if last_day in prices.index:
                    investment_dates.append(last_day)
            
            # Avanzar al siguiente mes
            if current_date.month == 12:
                current_date = current_date.replace(year=current_date.year + 1, month=1)
            else:
                current_date = current_date.replace(month=current_date.month + 1)
        
        # Simular inversiones
        total_invested = 0
        total_shares = 0
        
        for inv_date in investment_dates:
            if inv_date in prices.index:
                price = prices.loc[inv_date]
                shares_bought = monthly_investment / price
                total_invested += monthly_investment
                total_shares += shares_bought
        
        # Calcular valor final
        final_price = prices.iloc[-1]
        final_value = total_shares * final_price
        total_invested = total_invested
        
        # Calcular métricas
        total_return_abs = final_value - total_invested
        total_return_pct = (total_return_abs / total_invested) * 100 if total_invested > 0 else 0
        
        # CAGR aproximado
        days = (df_filtered.index[-1] - df_filtered.index[0]).days
        years = days / 365.25
        cagr = ((final_value / total_invested) ** (1 / years) - 1) * 100 if total_invested > 0 else 0
        
        # Para DCA, el drawdown es diferente (más complejo de calcular)
        # Implementación simplificada
        portfolio_values = []
        current_shares = 0
        current_investment = 0
        
        for date in prices.index:
            # Verificar si es fecha de inversión
            if date in investment_dates:
                current_investment += monthly_investment
                current_shares += monthly_investment / prices.loc[date]
            
            portfolio_values.append(current_shares * prices.loc[date])
        
        # Calcular drawdown máximo de la curva de valores
        portfolio_series = pd.Series(portfolio_values, index=prices.index)
        running_max = portfolio_series.expanding().max()
        drawdown = (portfolio_series - running_max) / running_max
        max_drawdown = drawdown.min() * 100
        
        # Calcular volatilidad de retornos mensuales
        monthly_returns = []
        prev_value = None
        
        for date, value in zip(prices.index, portfolio_values):
            if date.day == investment_day:  # Evaluar mensualmente
                if prev_value is not None and prev_value > 0:
                    monthly_return = (value - prev_value) / prev_value
                    monthly_returns.append(monthly_return)
                prev_value = value
        
        if monthly_returns:
            monthly_vol = np.std(monthly_returns)
            annual_vol = monthly_vol * np.sqrt(12) * 100
        else:
            annual_vol = 0
        
        return StrategyResult(
            strategy_name="Dollar Cost Averaging",
            initial_investment=total_invested,
            final_value=round(final_value, 2),
            total_return=round(total_return_pct, 2),
            total_return_abs=round(total_return_abs, 2),
            cagr=round(cagr, 2),
            max_drawdown=round(max_drawdown, 2),
            volatility=round(annual_vol, 2),
            trades_count=len(investment_dates),
            start_date=df_filtered.index[0],
            end_date=df_filtered.index[-1]
        )
    
    def compare_strategies(self, df: pd.DataFrame, 
                          initial_investment: float = 10000,
                          monthly_investment: float = 1000) -> Dict:
        """
        Comparar múltiples estrategias.
        
        Args:
            df: DataFrame con datos históricos
            initial_investment: Inversión inicial para Buy & Hold
            monthly_investment: Inversión mensual para DCA
            
        Returns:
            Diccionario con resultados de todas las estrategias
        """
        results = {}
        
        # Buy & Hold
        try:
            bh_result = self.buy_and_hold(df, initial_investment)
            results['buy_hold'] = bh_result
        except Exception as e:
            results['buy_hold_error'] = str(e)
        
        # Dollar Cost Averaging
        try:
            dca_result = self.dollar_cost_averaging(df, monthly_investment)
            results['dca'] = dca_result
        except Exception as e:
            results['dca_error'] = str(e)
        
        return results
    
    def _filter_by_dates(self, df: pd.DataFrame, 
                        start_date: Optional[str], 
                        end_date: Optional[str]) -> pd.DataFrame:
        """
        Filtrar DataFrame por rango de fechas.
        
        Args:
            df: DataFrame original
            start_date: Fecha de inicio (string)
            end_date: Fecha de fin (string)
            
        Returns:
            DataFrame filtrado
        """
        df_filtered = df.copy()
        
        if start_date:
            try:
                start_dt = pd.to_datetime(start_date)
                df_filtered = df_filtered[df_filtered.index >= start_dt]
            except (ValueError, TypeError):
                pass
        
        if end_date:
            try:
                end_dt = pd.to_datetime(end_date)
                df_filtered = df_filtered[df_filtered.index <= end_dt]
            except (ValueError, TypeError):
                pass
        
        return df_filtered
    
    def calculate_metrics(self, df: pd.DataFrame) -> Dict:
        """
        Calcular métricas generales de desempeño.
        
        Args:
            df: DataFrame con datos históricos
            
        Returns:
            Diccionario con métricas calculadas
        """
        if 'Returns' not in df.columns:
            df = df.copy()
            df['Returns'] = df['Close'].pct_change()
        
        returns = df['Returns'].dropna()
        
        if len(returns) == 0:
            return {}
        
        # Métricas básicas
        total_return = (df['Close'].iloc[-1] / df['Close'].iloc[0] - 1) * 100
        
        # Volatilidad
        daily_vol = returns.std()
        annual_vol = daily_vol * np.sqrt(252) * 100
        
        # Sharpe Ratio (simplificado)
        if annual_vol > 0:
            sharpe = (total_return/100 - self.risk_free_rate) / (annual_vol/100)
        else:
            sharpe = 0
        
        # Sortino Ratio (solo downside deviation)
        negative_returns = returns[returns < 0]
        downside_dev = negative_returns.std() if len(negative_returns) > 0 else 0
        annual_downside = downside_dev * np.sqrt(252) * 100 if downside_dev > 0 else 0
        sortino = (total_return/100 - self.risk_free_rate) / (annual_downside/100) if annual_downside > 0 else 0
        
        # Drawdown máximo
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min() * 100
        
        return {
            'total_return_percent': round(total_return, 2),
            'annual_volatility_percent': round(annual_vol, 2),
            'sharpe_ratio': round(sharpe, 2),
            'sortino_ratio': round(sortino, 2),
            'max_drawdown_percent': round(max_drawdown, 2),
            'positive_days': len(returns[returns > 0]),
            'negative_days': len(returns[returns < 0]),
            'total_days': len(returns),
            'avg_daily_return': round(returns.mean() * 100, 4)
        }