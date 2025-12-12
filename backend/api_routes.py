"""
backend/api_routes.py - Rutas API para la aplicación
"""

from flask import request, jsonify, current_app
from backend import api_blueprint
from backend.data_manager import DataManager
from backend.strategy_simulator import StrategySimulator
import json
from datetime import datetime


# Inicializar gestores
data_manager = DataManager()
strategy_simulator = StrategySimulator()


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
            'data': json.loads(df.reset_index().to_json(orient='records', date_format='iso'))
        }
        
        return jsonify(result)
        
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
        
        # Validar pesos sumen 1 (aproximadamente)
        total_weight = sum(item.get('weight', 0) for item in portfolio)
        if abs(total_weight - 1.0) > 0.01:  # Tolerancia del 1%
            return jsonify({'error': 'Los pesos deben sumar 1'}), 400
        
        # Obtener datos para cada ticker
        tickers = [item['ticker'] for item in portfolio]
        weights = [item['weight'] for item in portfolio]
        
        # Esto es un placeholder para funcionalidad completa
        # En una implementación real, aquí se calcularían:
        # 1. Retornos del portafolio
        # 2. Volatilidad
        # 3. Matriz de correlación
        # 4. Ratio de Sharpe
        # 5. Diversificación
        
        response = {
            'portfolio': portfolio,
            'period': period,
            'initial_investment': initial_investment,
            'analysis': {
                'note': 'Análisis de portafolio será implementado en Unidad 3 completa',
                'tickers_analyzed': tickers,
                'weights': weights,
                'total_weight': total_weight
            },
            'recommendations': [
                'Implementar matriz de covarianza',
                'Calcular correlaciones',
                'Optimizar pesos con Markowitz'
            ]
        }
        
        return jsonify(response)
        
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
