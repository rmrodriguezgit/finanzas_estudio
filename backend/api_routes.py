"""
backend/api_routes.py - Rutas API para la aplicación
"""

from flask import request, jsonify, current_app
from backend import api_blueprint
from backend.data_manager import DataManager
from backend.strategy_simulator import StrategySimulator
from backend.forex_derivatives import ForexDerivativesEngine
import json
from datetime import datetime
from dataclasses import asdict, is_dataclass
from enum import Enum
import math
import numpy as np
import pandas as pd


# Inicializar gestores
data_manager = DataManager()
strategy_simulator = StrategySimulator()
forex_engine = ForexDerivativesEngine()


def sanitize_for_json(value):
    """
    Convertir estructuras complejas a tipos JSON-safe y reemplazar NaN/inf.
    """
    if is_dataclass(value):
        value = asdict(value)
    
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    
    if isinstance(value, dict):
        return {k: sanitize_for_json(v) for k, v in value.items()}
    
    if isinstance(value, (list, tuple, set)):
        return [sanitize_for_json(v) for v in value]
    
    if isinstance(value, pd.Series):
        return sanitize_for_json(value.where(pd.notna(value), None).tolist())
    
    if isinstance(value, pd.DataFrame):
        return sanitize_for_json(value.where(pd.notna(value), None).to_dict(orient='records'))
    
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    
    if isinstance(value, np.ndarray):
        return sanitize_for_json(value.tolist())
    
    if isinstance(value, np.generic):
        return sanitize_for_json(value.item())
    
    if isinstance(value, Enum):
        return value.value
    
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    
    return value


@api_blueprint.route('/health', methods=['GET'])
def health_check():
    """Endpoint de verificación de salud."""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'service': 'quant-finance-api',
        'version': '1.0.0'
    })


@api_blueprint.route('/stock/<ticker>', methods=['GET'])
def get_stock_data(ticker):
    """
    Obtener datos históricos de una acción.
    
    GET /api/stock/AAPL?period=1y&interval=1d&format=json
    """
    try:
        # Parámetros de consulta
        period = request.args.get('period', '1y')
        interval = request.args.get('interval', '1d')
        format_type = request.args.get('format', 'json')
        
        # Validar ticker
        if not data_manager.validate_ticker(ticker):
            return jsonify({'error': 'Ticker inválido o no permitido'}), 400
        
        # Obtener datos
        df = data_manager.get_stock_data(ticker, period, interval)
        
        if df.empty:
            return jsonify({'error': 'No se encontraron datos'}), 404
        
        # Preparar respuesta según formato
        if format_type == 'csv':
            csv_data = df.to_csv()
            return csv_data, 200, {'Content-Type': 'text/csv'}
        
        safe_df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
        reset_df = safe_df.reset_index()
        if 'Date' in reset_df.columns:
            reset_df['Date'] = reset_df['Date'].apply(
                lambda x: x.isoformat() if hasattr(x, 'isoformat') else x
            )
        
        def clean_value(val):
            if isinstance(val, float):
                if math.isnan(val) or math.isinf(val):
                    return None
                return val
            if isinstance(val, (np.floating, np.integer)):
                val = float(val)
                if math.isnan(val) or math.isinf(val):
                    return None
                return val
            return val
        
        records = []
        for row in reset_df.to_dict(orient='records'):
            cleaned = {k: clean_value(v) for k, v in row.items()}
            records.append(cleaned)
        
        # Formato JSON por defecto
        result = {
            'ticker': ticker.upper(),
            'period': period,
            'interval': interval,
            'data_points': len(df),
            'start_date': df.index[0].isoformat(),
            'end_date': df.index[-1].isoformat(),
            'data_source': df.attrs.get('source', 'unknown'),
            'columns': list(df.columns),
            'data': records
        }
        
        return jsonify(sanitize_for_json(result))
        
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        current_app.logger.error(f"Error en get_stock_data: {str(e)}")
        return jsonify({'error': 'Error interno del servidor'}), 500


@api_blueprint.route('/stock/<ticker>/info', methods=['GET'])
def get_stock_info(ticker):
    """Obtener información general de una acción."""
    try:
        info = data_manager.get_stock_info(ticker)
        
        if 'error' in info:
            return jsonify(info), 400
        
        return jsonify(info)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_blueprint.route('/strategies/compare', methods=['POST'])
def compare_strategies():
    """
    Comparar estrategias de inversión.
    
    POST /api/strategies/compare
    {
        "ticker": "AAPL",
        "period": "5y",
        "initial_investment": 10000,
        "monthly_investment": 1000,
        "strategies": ["buy_hold", "dca"]
    }
    """
    try:
        data = request.get_json()
        
        # Validar datos de entrada
        required_fields = ['ticker']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Campo requerido faltante: {field}'}), 400
        
        ticker = data['ticker']
        period = data.get('period', '5y')
        initial_investment = float(data.get('initial_investment', 10000))
        monthly_investment = float(data.get('monthly_investment', 1000))
        
        # Obtener datos
        df = data_manager.get_stock_data(ticker, period)
        
        # Comparar estrategias
        results = strategy_simulator.compare_strategies(
            df, initial_investment, monthly_investment
        )
        
        # Formatear resultados para JSON
        formatted_results = {}
        for key, result in results.items():
            if hasattr(result, '__dict__'):
                # Convertir dataclass a dict
                result_dict = result.__dict__.copy()
                # Convertir datetime a string
                for k, v in result_dict.items():
                    if isinstance(v, datetime):
                        result_dict[k] = v.isoformat()
                formatted_results[key] = result_dict
            else:
                formatted_results[key] = result
        
        # Calcular métricas generales
        metrics = strategy_simulator.calculate_metrics(df)
        
        response = {
            'ticker': ticker.upper(),
            'period': period,
            'initial_investment': initial_investment,
            'monthly_investment': monthly_investment,
            'strategies': formatted_results,
            'market_metrics': metrics,
            'analysis_date': datetime.now().isoformat()
        }
        
        return jsonify(response)
        
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        current_app.logger.error(f"Error en compare_strategies: {str(e)}")
        return jsonify({'error': 'Error interno del servidor'}), 500


@api_blueprint.route('/portfolio/analyze', methods=['POST'])
def analyze_portfolio():
    """
    Análisis básico de portafolio (Unidad 3).
    
    POST /api/portfolio/analyze
    {
        "portfolio": [
            {"ticker": "AAPL", "weight": 0.4},
            {"ticker": "MSFT", "weight": 0.3},
            {"ticker": "GOOGL", "weight": 0.3}
        ],
        "period": "1y",
        "initial_investment": 10000
    }
    """
    try:
        data = request.get_json()
        
        # Validar portafolio
        if 'portfolio' not in data or not isinstance(data['portfolio'], list):
            return jsonify({'error': 'Portfolio inválido'}), 400
        
        portfolio = data['portfolio']
        period = data.get('period', '1y')
        initial_investment = float(data.get('initial_investment', 10000))
        risk_free_rate = float(data.get('risk_free_rate', 0.02))
        
        # Validar pesos sumen 1 (aproximadamente)
        total_weight = sum(item.get('weight', 0) for item in portfolio)
        if abs(total_weight - 1.0) > 0.01:  # Tolerancia del 1%
            return jsonify({'error': 'Los pesos deben sumar 1'}), 400
        
        # Obtener datos para cada ticker
        tickers = [item['ticker'] for item in portfolio]
        weights = [item['weight'] for item in portfolio]
        
        price_frames = []
        valid_tickers = []
        valid_weights = []
        
        for item in portfolio:
            ticker = item['ticker']
            try:
                df = data_manager.get_stock_data(ticker, period)
                if 'Close' not in df.columns or df['Close'].empty:
                    continue
                df = df.copy()
                idx = pd.to_datetime(df.index)
                try:
                    idx = idx.tz_localize(None)
                except (TypeError, AttributeError):
                    pass
                df.index = idx.normalize()
                price_frames.append(df[['Close']].rename(columns={'Close': ticker}))
                valid_tickers.append(ticker)
                valid_weights.append(item['weight'])
            except Exception as fetch_error:
                current_app.logger.warning(f"No se pudo obtener datos para {ticker}: {fetch_error}")
        
        if not price_frames:
            return jsonify({'error': 'No se pudieron obtener datos para los tickers proporcionados'}), 400
        
        prices_df = pd.concat(price_frames, axis=1).dropna()
        if prices_df.empty or len(prices_df) < 2:
            return jsonify({'error': 'Datos insuficientes para análisis'}), 400
        
        returns_df = prices_df.pct_change().dropna()
        if returns_df.empty:
            return jsonify({'error': 'No se pudieron calcular retornos del portafolio'}), 400
        
        weight_array = np.array(valid_weights)
        weight_array = weight_array / weight_array.sum()
        
        portfolio_returns = returns_df.dot(weight_array)
        cumulative_returns = (1 + portfolio_returns).cumprod()
        
        benchmark_ticker = 'SPY'
        benchmark_series = None
        benchmark_returns = None
        
        try:
            benchmark_df = data_manager.get_stock_data(benchmark_ticker, period)
            if 'Close' in benchmark_df.columns:
                benchmark_df = benchmark_df.copy()
                idx = pd.to_datetime(benchmark_df.index)
                try:
                    idx = idx.tz_localize(None)
                except (TypeError, AttributeError):
                    pass
                benchmark_df.index = idx.normalize()
                benchmark_series = benchmark_df['Close']
                benchmark_series = benchmark_series.reindex(prices_df.index).ffill().dropna()
                if len(benchmark_series) >= 2:
                    benchmark_returns = benchmark_series.pct_change().dropna()
        except Exception as bench_error:
            current_app.logger.warning(f"No se pudo obtener benchmark: {bench_error}")
        
        final_multiplier = cumulative_returns.iloc[-1]
        final_value = initial_investment * final_multiplier
        total_return_pct = (final_value / initial_investment - 1) * 100
        
        days = (prices_df.index[-1] - prices_df.index[0]).days
        years = days / 365.25 if days > 0 else 1
        annual_return_pct = ((final_value / initial_investment) ** (1 / years) - 1) * 100 if years > 0 else total_return_pct
        
        daily_vol = portfolio_returns.std()
        annual_volatility_pct = daily_vol * np.sqrt(252) * 100
        
        sharpe_ratio = None
        sortino_ratio = None
        if annual_volatility_pct > 0:
            sharpe_ratio = (annual_return_pct/100 - risk_free_rate) / (annual_volatility_pct/100)
        
        negative_returns = portfolio_returns[portfolio_returns < 0]
        if len(negative_returns) > 0:
            downside_dev = negative_returns.std()
            if downside_dev and downside_dev > 0:
                downside_annual = downside_dev * np.sqrt(252)
                sortino_ratio = (annual_return_pct/100 - risk_free_rate) / downside_annual
        
        running_max = cumulative_returns.cummax()
        drawdown = cumulative_returns / running_max - 1
        max_drawdown_pct = drawdown.min() * 100
        
        var_95 = portfolio_returns.mean() - 1.65 * portfolio_returns.std()
        var_95_pct = var_95 * np.sqrt(252) * 100
        
        diversification_score = round((1 - np.sum(weight_array ** 2)) * 10, 2)
        
        performance_values = (initial_investment * cumulative_returns).tolist()
        performance_dates = [idx.isoformat() for idx in cumulative_returns.index]
        
        correlation_matrix = returns_df.corr().round(4).replace({np.nan: None}).to_dict()
        
        benchmark_data = None
        if benchmark_returns is not None and not benchmark_returns.empty:
            benchmark_cumulative = (1 + benchmark_returns).cumprod()
            benchmark_final_multiplier = benchmark_cumulative.iloc[-1]
            benchmark_final_value = initial_investment * benchmark_final_multiplier
            benchmark_total_return_pct = (benchmark_final_value / initial_investment - 1) * 100
            if years > 0:
                benchmark_annual_return_pct = ((benchmark_final_value / initial_investment) ** (1 / years) - 1) * 100
            else:
                benchmark_annual_return_pct = benchmark_total_return_pct
            benchmark_data = {
                'ticker': benchmark_ticker,
                'final_value': benchmark_final_value,
                'total_return_pct': benchmark_total_return_pct,
                'annual_return_pct': benchmark_annual_return_pct,
                'dates': [idx.isoformat() for idx in benchmark_cumulative.index],
                'values': (initial_investment * benchmark_cumulative).tolist()
            }
        
        asset_breakdown = []
        for i, ticker in enumerate(valid_tickers):
            series = prices_df[ticker]
            asset_return = (series.iloc[-1] / series.iloc[0]) - 1
            initial_allocation = initial_investment * weight_array[i]
            final_allocation = initial_allocation * (1 + asset_return)
            asset_breakdown.append({
                'ticker': ticker,
                'weight_pct': weight_array[i] * 100,
                'initial_value': initial_allocation,
                'final_value': final_allocation,
                'return_pct': asset_return * 100
            })
        
        risk_metrics = [
            {'name': 'Volatilidad Anual', 'value': f"{annual_volatility_pct:.2f}%", 'level': 'warning', 'icon': 'wave-square'},
            {'name': 'Ratio de Sharpe', 'value': f"{sharpe_ratio:.2f}" if sharpe_ratio is not None else 'N/A', 'level': 'success', 'icon': 'chart-line'},
            {'name': 'Ratio de Sortino', 'value': f"{sortino_ratio:.2f}" if sortino_ratio is not None else 'N/A', 'level': 'success', 'icon': 'level-up-alt'},
            {'name': 'Drawdown Máximo', 'value': f"{max_drawdown_pct:.2f}%", 'level': 'danger', 'icon': 'arrow-down'},
            {'name': 'VaR 95%', 'value': f"{var_95_pct:.2f}%", 'level': 'info', 'icon': 'shield-alt'}
        ]
        
        recommendations = [
            'Considera rebalancear trimestralmente para mantener los pesos objetivo.',
            'Evalúa incluir activos defensivos para reducir la volatilidad.',
            'Analiza correlaciones para evitar concentración sectorial.'
        ]
        
        response = {
            'portfolio': portfolio,
            'period': period,
            'initial_investment': initial_investment,
            'metrics': {
                'final_value': final_value,
                'total_return_pct': total_return_pct,
                'annual_return_pct': annual_return_pct,
                'annual_volatility_pct': annual_volatility_pct,
                'sharpe_ratio': sharpe_ratio,
                'sortino_ratio': sortino_ratio,
                'max_drawdown_pct': max_drawdown_pct,
                'diversification_score': diversification_score,
                'var_95_pct': var_95_pct
            },
            'risk_metrics': risk_metrics,
            'performance': {
                'dates': performance_dates,
                'values': performance_values,
                'returns': portfolio_returns.tolist()
            },
            'benchmark': benchmark_data,
            'correlation_matrix': correlation_matrix,
            'asset_breakdown': asset_breakdown,
            'recommendations': recommendations,
            'analysis': {
                'tickers_analyzed': valid_tickers,
                'data_points': len(prices_df),
                'start_date': prices_df.index[0].isoformat(),
                'end_date': prices_df.index[-1].isoformat()
            }
        }
        
        return jsonify(sanitize_for_json(response))
        
    except Exception as e:
        current_app.logger.error(f"Error en analyze_portfolio: {str(e)}")
        return jsonify({'error': str(e)}), 500


@api_blueprint.route('/export/<ticker>', methods=['GET'])
def export_data(ticker):
    """Exportar datos a CSV."""
    try:
        period = request.args.get('period', '1y')
        
        # Exportar a CSV
        filepath = data_manager.export_to_csv(ticker, period)
        filename = filepath.split('/')[-1]
        
        return jsonify({
            'message': 'Datos exportados exitosamente',
            'filename': filename,
            'filepath': filepath,
            'download_url': f'/api/download/{filename}'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

"""
Agregar estas rutas al archivo backend/api_routes.py existente
"""

@api_blueprint.route('/technical/analyze', methods=['POST'])
def technical_analysis():
    """
    Análisis técnico completo.
    
    POST /api/technical/analyze
    {
        "ticker": "AAPL",
        "data": [...],  # Datos históricos
        "period": "1y",
        "interval": "1d"
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'data' not in data:
            return jsonify({'error': 'Datos requeridos'}), 400
        
        # Convertir datos a DataFrame
        df_data = data['data']
        df = pd.DataFrame(df_data)
        
        # Convertir fecha a datetime
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
            df.set_index('Date', inplace=True)
        
        # Verificar columnas requeridas
        required_columns = ['Open', 'High', 'Low', 'Close']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            return jsonify({'error': f'Columnas faltantes: {missing_columns}'}), 400
        
        # Realizar análisis técnico
        from backend.technical_analysis import TechnicalAnalyzer
        
        analyzer = TechnicalAnalyzer(df)
        analysis = analyzer.comprehensive_analysis()
        
        # Agregar datos originales para referencia
        analysis['original_data'] = df_data
        analysis['ticker'] = data.get('ticker', 'UNKNOWN')
        analysis['period'] = data.get('period', 'N/A')
        analysis['interval'] = data.get('interval', 'N/A')
        analysis['analysis_date'] = datetime.now().isoformat()
        
        return jsonify(sanitize_for_json(analysis))
        
    except Exception as e:
        current_app.logger.error(f"Error en análisis técnico: {str(e)}")
        return jsonify({'error': str(e)}), 500


@api_blueprint.route('/technical/indicators', methods=['POST'])
def get_technical_indicators():
    """
    Obtener indicadores técnicos específicos.
    
    POST /api/technical/indicators
    {
        "ticker": "AAPL",
        "data": [...],
        "indicators": ["sma", "rsi", "macd", "bollinger"]
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'data' not in data:
            return jsonify({'error': 'Datos requeridos'}), 400
        
        # Convertir datos a DataFrame
        df_data = data['data']
        df = pd.DataFrame(df_data)
        
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
            df.set_index('Date', inplace=True)
        
        # Verificar columnas
        required_columns = ['Open', 'High', 'Low', 'Close']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            return jsonify({'error': f'Columnas faltantes: {missing_columns}'}), 400
        
        from backend.technical_analysis import TechnicalAnalyzer
        
        analyzer = TechnicalAnalyzer(df)
        indicators = data.get('indicators', [])
        results = {}
        
        # Calcular indicadores solicitados
        if 'sma' in indicators:
            results['sma_20'] = analyzer.calculate_sma(20).__dict__
            results['sma_50'] = analyzer.calculate_sma(50).__dict__
        
        if 'ema' in indicators:
            results['ema_20'] = analyzer.calculate_ema(20).__dict__
        
        if 'rsi' in indicators:
            results['rsi'] = analyzer.calculate_rsi(14).__dict__
        
        if 'macd' in indicators:
            results['macd'] = analyzer.calculate_macd()
        
        if 'bollinger' in indicators:
            results['bollinger'] = analyzer.calculate_bollinger_bands()
        
        if 'fibonacci' in indicators:
            results['fibonacci'] = analyzer.calculate_fibonacci_retracement()
        
        if 'support_resistance' in indicators:
            sr = analyzer.calculate_support_resistance()
            results['support_resistance'] = {
                'supports': sr.support_levels,
                'resistances': sr.resistance_levels,
                'strength': sr.strength
            }
        
        if 'patterns' in indicators:
            results['patterns'] = analyzer.analyze_candlestick_patterns()
        
        return jsonify(sanitize_for_json(results))
        
    except Exception as e:
        current_app.logger.error(f"Error en indicadores técnicos: {str(e)}")
        return jsonify({'error': str(e)}), 500


@api_blueprint.route('/technical/candlestick', methods=['POST'])
def analyze_candlestick_patterns():
    """
    Análisis específico de patrones de velas.
    
    POST /api/technical/candlestick
    {
        "ticker": "AAPL",
        "data": [...]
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
        
        required_columns = ['Open', 'High', 'Low', 'Close']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            return jsonify({'error': f'Columnas faltantes: {missing_columns}'}), 400
        
        from backend.candle_patterns import CandlePatternDetector
        
        detector = CandlePatternDetector(df)
        patterns = detector.detect_all_patterns()
        
        # Agrupar por tipo de patrón
        grouped_patterns = {}
        for pattern in patterns:
            pattern_type = pattern['pattern']
            if pattern_type not in grouped_patterns:
                grouped_patterns[pattern_type] = []
            grouped_patterns[pattern_type].append(pattern)
        
        # Estadísticas
        stats = {
            'total_patterns': len(patterns),
            'bullish_patterns': len([p for p in patterns if 
                                     'BULLISH' in p['pattern'] or 
                                     'HAMMER' in p['pattern'] or
                                     'MORNING' in p['pattern']]),
            'bearish_patterns': len([p for p in patterns if 
                                     'BEARISH' in p['pattern'] or 
                                     'SHOOTING' in p['pattern'] or
                                     'EVENING' in p['pattern']]),
            'recent_patterns': patterns[-10:] if patterns else []
        }
        
        return jsonify(sanitize_for_json({
            'patterns': patterns,
            'grouped_patterns': grouped_patterns,
            'statistics': stats,
            'ticker': data.get('ticker', 'UNKNOWN'),
            'analysis_date': datetime.now().isoformat()
        }))
    
    except Exception as e:
        current_app.logger.error(f"Error en análisis de velas: {str(e)}")
        return jsonify({'error': str(e)}), 500


@api_blueprint.route('/forex/market', methods=['GET'])
def forex_market_snapshot():
    """
    Obtener snapshot del mercado FOREX.
    
    GET /api/forex/market?pair=EURUSD&period=6mo&interval=1h
    """
    try:
        pair = request.args.get('pair', 'EURUSD')
        period = request.args.get('period')
        interval = request.args.get('interval')
        snapshot = forex_engine.fetch_market_snapshot(pair, period, interval)
        return jsonify(sanitize_for_json(snapshot))
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        current_app.logger.error(f"Error en forex_market_snapshot: {str(e)}")
        return jsonify({'error': 'Error interno del servidor'}), 500


@api_blueprint.route('/forex/trade', methods=['POST'])
def forex_trade_simulation():
    """
    Simular operación FOREX con fees, spreads, SL/TP.
    """
    try:
        data = request.get_json() or {}
        pair = data.get('pair', 'EURUSD')
        direction = data.get('direction', 'long').lower()
        if direction not in {'long', 'short'}:
            return jsonify({'error': 'La dirección debe ser long o short'}), 400
        capital = float(data.get('capital', 10000))
        leverage = float(data.get('leverage', 10))
        stop_loss_pct = float(data.get('stop_loss_pct', 0.01))
        take_profit_pct = float(data.get('take_profit_pct', 0.02))
        spread_pips = float(data.get('spread_pips', 1.0))
        fee_per_lot = float(data.get('fee_per_lot', 5.0))
        if stop_loss_pct > 1:
            stop_loss_pct /= 100
        if take_profit_pct > 1:
            take_profit_pct /= 100
        result = forex_engine.simulate_trade(
            pair=pair,
            direction=direction,
            capital=capital,
            leverage=leverage,
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct,
            spread_pips=spread_pips,
            fee_per_lot=fee_per_lot
        )
        response = {
            'inputs': {
                'pair': pair,
                'direction': direction,
                'capital': capital,
                'leverage': leverage,
                'stop_loss_pct': stop_loss_pct * 100,
                'take_profit_pct': take_profit_pct * 100,
                'spread_pips': spread_pips,
                'fee_per_lot': fee_per_lot
            },
            'result': result
        }
        return jsonify(sanitize_for_json(response))
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        current_app.logger.error(f"Error en forex_trade_simulation: {str(e)}")
        return jsonify({'error': 'Error interno del servidor'}), 500


@api_blueprint.route('/forex/backtest', methods=['POST'])
def forex_backtest():
    """
    Ejecutar backtest sencillo (MA crossover) para pares FOREX.
    """
    try:
        data = request.get_json() or {}
        pair = data.get('pair', 'EURUSD')
        period = data.get('period', '1y')
        fast_ma = int(data.get('fast_ma', 20))
        slow_ma = int(data.get('slow_ma', 50))
        if fast_ma >= slow_ma:
            return jsonify({'error': 'La media rápida debe ser menor que la lenta'}), 400
        result = forex_engine.backtest_strategy(pair, period, fast_ma, slow_ma)
        response = {
            'inputs': {
                'pair': pair,
                'period': period,
                'fast_ma': fast_ma,
                'slow_ma': slow_ma
            },
            'result': result
        }
        return jsonify(sanitize_for_json(response))
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        current_app.logger.error(f"Error en forex_backtest: {str(e)}")
        return jsonify({'error': 'Error interno del servidor'}), 500


@api_blueprint.route('/derivatives/options', methods=['POST'])
def derivatives_pricing():
    """
    Calcular precios de opciones, forwards/futuros y griegas.
    """
    try:
        data = request.get_json() or {}
        spot = float(data.get('spot', 1.1))
        strike = float(data.get('strike', spot))
        rate = float(data.get('rate', 0.02))
        volatility = float(data.get('volatility', 0.15))
        maturity_years = data.get('maturity_years')
        maturity_days = data.get('maturity_days')
        if maturity_years is not None:
            maturity = float(maturity_years)
        elif maturity_days is not None:
            maturity = float(maturity_days) / 365
        else:
            maturity = 0.5
        if maturity <= 0:
            return jsonify({'error': 'La madurez debe ser mayor a 0'}), 400
        option_result = forex_engine.price_option(
            spot=spot,
            strike=strike,
            rate=rate,
            time_to_maturity=maturity,
            volatility=volatility
        )
        forward_price = None
        rate_foreign = data.get('rate_foreign')
        if rate_foreign is not None:
            forward_price = forex_engine.price_forward(
                spot=spot,
                rate_domestic=rate,
                rate_foreign=float(rate_foreign),
                time_to_maturity=maturity
            )
        future_price = None
        carrying_cost = data.get('carrying_cost')
        if carrying_cost is not None:
            future_price = forex_engine.price_future(
                spot=spot,
                carrying_cost=float(carrying_cost),
                time_to_maturity=maturity
            )
        swap_data = None
        swap_params = data.get('swap')
        if isinstance(swap_params, dict):
            swap_data = forex_engine.price_swap(
                notional=float(swap_params.get('notional', 0)),
                fixed_rate=float(swap_params.get('fixed_rate', 0)),
                float_rate=float(swap_params.get('float_rate', 0)),
                tenor_years=float(swap_params.get('tenor_years', 1))
            )
        response = {
            'inputs': {
                'spot': spot,
                'strike': strike,
                'rate': rate,
                'volatility': volatility,
                'maturity_years': maturity,
                'rate_foreign': float(rate_foreign) if rate_foreign is not None else None,
                'carrying_cost': float(carrying_cost) if carrying_cost is not None else None
            },
            'options': option_result,
            'forward_price': forward_price,
            'future_price': future_price,
            'swap': swap_data
        }
        return jsonify(sanitize_for_json(response))
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        current_app.logger.error(f"Error en derivatives_pricing: {str(e)}")
        return jsonify({'error': 'Error interno del servidor'}), 500


@api_blueprint.route('/derivatives/portfolio', methods=['POST'])
def derivatives_portfolio():
    """
    Analizar portafolio de derivados / forex.
    """
    try:
        data = request.get_json() or {}
        positions = data.get('positions')
        if not positions or not isinstance(positions, list):
            return jsonify({'error': 'Debe proporcionar una lista de posiciones'}), 400
        result = forex_engine.analyze_portfolio(positions)
        response = {
            'inputs': positions,
            'analysis': result
        }
        return jsonify(sanitize_for_json(response))
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        current_app.logger.error(f"Error en derivatives_portfolio: {str(e)}")
        return jsonify({'error': 'Error interno del servidor'}), 500
