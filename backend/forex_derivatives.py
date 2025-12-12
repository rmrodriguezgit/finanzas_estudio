"""backend/forex_derivatives.py - Herramientas para Unidad 5 (FOREX y Derivados)."""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple
from difflib import get_close_matches
import hashlib
import time

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm
from config import Config
from backend.yfinance_utils import RateLimitState, is_rate_limit_error


@dataclass
class ForexMarketSnapshot:
    pair: str
    symbol: str
    last_price: float
    change_pct: float
    volatility: float
    atr: float
    history: List[Dict]
    technical_levels: Dict[str, float]
    used_period: str
    used_interval: str


@dataclass
class ForexTradeResult:
    pair: str
    direction: str
    capital: float
    leverage: float
    entry_price: float
    exit_price: float
    gross_pnl: float
    net_pnl: float
    return_pct: float
    hit_stop: bool
    hit_target: bool
    stats: Dict[str, float]


@dataclass
class BacktestResult:
    pair: str
    trades: int
    win_rate: float
    total_return_pct: float
    sharpe: float
    equity_curve: List[float]
    metrics: Dict[str, float]


@dataclass
class OptionPricingResult:
    spot: float
    strike: float
    maturity: float
    rate: float
    volatility: float
    call_price: float
    put_price: float
    greeks: Dict[str, float]


@dataclass
class PortfolioAnalysis:
    total_notional: float
    delta_equivalent: float
    cash_flows: List[Dict[str, float]]
    greeks: Dict[str, float]
    stress_tests: Dict[str, float]


class ForexDerivativesEngine:
    """Motor de cálculo para la Unidad 5."""

    FOREX_SYMBOLS: Dict[str, str] = {
        'EURUSD': 'EURUSD=X',
        'GBPUSD': 'GBPUSD=X',
        'USDJPY': 'USDJPY=X',
        'AUDUSD': 'AUDUSD=X',
        'USDCAD': 'CAD=X',
        'USDCHF': 'CHF=X',
        'NZDUSD': 'NZDUSD=X',
        'EURJPY': 'EURJPY=X',
        'EURGBP': 'EURGBP=X',
        'GBPJPY': 'GBPJPY=X',
        'JPYMXN': 'JPYMXN=X'
    }
    FOREX_ALIASES: Dict[str, str] = {
        'JPYMNX': 'JPYMXN'
    }

    def __init__(self):
        self.default_period = '6mo'
        self.default_interval = '1h'
        self.cache_ttl = 180
        self._data_cache: Dict[Tuple[str, str, str], Tuple[float, pd.DataFrame]] = {}
        self.max_retries = max(1, int(getattr(Config, 'YFINANCE_MAX_RETRIES', 3)))
        self.retry_backoff = max(1.0, float(getattr(Config, 'YFINANCE_RETRY_BACKOFF', 1.5)))
        cooldown = int(getattr(Config, 'YFINANCE_RATE_LIMIT_COOLDOWN', 120))
        self._rate_limit_state = RateLimitState(cooldown=cooldown)

    # ------------------------------------------------------------------
    # Market Data
    # ------------------------------------------------------------------
    def fetch_market_snapshot(self, pair: str, period: str = None,
                               interval: str = None) -> ForexMarketSnapshot:
        symbol = self._resolve_symbol(pair)
        requested_period = period or self.default_period
        requested_interval = interval or self.default_interval

        hist, used_period, used_interval = self._download_market_data(
            symbol, requested_period, requested_interval
        )
        if hist.empty:
            hist = self._generate_fx_sample_data(symbol, requested_period, requested_interval)
            used_period = requested_period
            used_interval = requested_interval
        hist = hist.dropna()
        last_close = float(hist['Close'].iloc[-1])
        prev_close = float(hist['Close'].iloc[-2]) if len(hist) > 1 else last_close
        change_pct = (last_close - prev_close) / prev_close * 100 if prev_close else 0
        returns = hist['Close'].pct_change().dropna()
        volatility = float(returns.std() * math.sqrt(252) * 100) if not returns.empty else 0
        atr = self._calculate_atr(hist)
        levels = self._calculate_levels(hist)
        history_payload = hist.reset_index().rename(columns={'index': 'Date'})
        history_payload['Date'] = history_payload['Date'].dt.strftime('%Y-%m-%d %H:%M')
        return ForexMarketSnapshot(
            pair=pair.upper(),
            symbol=symbol,
            last_price=last_close,
            change_pct=change_pct,
            volatility=volatility,
            atr=atr,
            history=history_payload.to_dict(orient='records'),
            technical_levels=levels,
            used_period=used_period,
            used_interval=used_interval
        )

    def _calculate_atr(self, df: pd.DataFrame, window: int = 14) -> float:
        high_low = df['High'] - df['Low']
        high_close = (df['High'] - df['Close'].shift()).abs()
        low_close = (df['Low'] - df['Close'].shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = tr.rolling(window=window).mean().iloc[-1]
        return float(atr) if not math.isnan(atr) else 0.0

    def _calculate_levels(self, df: pd.DataFrame) -> Dict[str, float]:
        last = df['Close'].iloc[-1]
        mean = df['Close'].rolling(window=50).mean().iloc[-1]
        std = df['Close'].rolling(window=50).std().iloc[-1]
        return {
            'support': float(mean - 1.5 * std) if not math.isnan(mean) else float(last * 0.99),
            'resistance': float(mean + 1.5 * std) if not math.isnan(mean) else float(last * 1.01),
            'pivot': float(mean) if not math.isnan(mean) else float(last)
        }

    # ------------------------------------------------------------------
    # Trading Simulator
    # ------------------------------------------------------------------
    def simulate_trade(self, pair: str, direction: str, capital: float,
                       leverage: float, stop_loss_pct: float, take_profit_pct: float,
                       spread_pips: float, fee_per_lot: float) -> ForexTradeResult:
        snapshot = self.fetch_market_snapshot(pair)
        entry = snapshot.last_price
        pip_value = entry * 0.0001
        spread_cost = spread_pips * pip_value
        position_size = capital * leverage
        stop_trigger = entry * (1 - stop_loss_pct) if direction == 'long' else entry * (1 + stop_loss_pct)
        target_trigger = entry * (1 + take_profit_pct) if direction == 'long' else entry * (1 - take_profit_pct)
        recent_closes = [row['Close'] for row in snapshot.history[-50:]]
        min_close = min(recent_closes) if recent_closes else entry
        max_close = max(recent_closes) if recent_closes else entry
        hit_stop = (min_close <= stop_trigger) if direction == 'long' else (max_close >= stop_trigger)
        hit_target = (max_close >= target_trigger) if direction == 'long' else (min_close <= target_trigger)
        exit_price = entry
        if direction == 'long':
            if hit_stop and hit_target:
                exit_price = stop_trigger if abs(stop_trigger - entry) < abs(target_trigger - entry) else target_trigger
            elif hit_stop:
                exit_price = stop_trigger
            elif hit_target:
                exit_price = target_trigger
        else:
            if hit_stop and hit_target:
                exit_price = stop_trigger if abs(stop_trigger - entry) < abs(target_trigger - entry) else target_trigger
            elif hit_stop:
                exit_price = stop_trigger
            elif hit_target:
                exit_price = target_trigger
        price_move = (exit_price - entry) * (1 if direction == 'long' else -1)
        gross_pnl = price_move * leverage * (capital / entry)
        costs = spread_cost * leverage + fee_per_lot
        net_pnl = gross_pnl - costs
        return_pct = (net_pnl / capital) * 100 if capital else 0
        stats = {
            'spread_cost': spread_cost,
            'pip_value': pip_value,
            'position_size': position_size
        }
        return ForexTradeResult(
            pair=pair.upper(),
            direction=direction,
            capital=capital,
            leverage=leverage,
            entry_price=entry,
            exit_price=float(exit_price),
            gross_pnl=float(gross_pnl),
            net_pnl=float(net_pnl),
            return_pct=float(return_pct),
            hit_stop=bool(hit_stop),
            hit_target=bool(hit_target),
            stats=stats
        )

    def backtest_strategy(self, pair: str, period: str = '1y', fast_ma: int = 20,
                           slow_ma: int = 50) -> BacktestResult:
        symbol = self._resolve_symbol(pair)
        hist, _, _ = self._download_market_data(symbol, period, '1d')
        if hist.empty:
            hist = self._generate_fx_sample_data(symbol, period, '1d')
        df = hist[['Close']].copy()
        df['fast'] = df['Close'].rolling(window=fast_ma).mean()
        df['slow'] = df['Close'].rolling(window=slow_ma).mean()
        df.dropna(inplace=True)
        df['signal'] = np.where(df['fast'] > df['slow'], 1, -1)
        df['return'] = df['Close'].pct_change().fillna(0)
        df['strategy'] = df['signal'].shift(1).fillna(0) * df['return']
        equity = (1 + df['strategy']).cumprod()
        wins = (df['strategy'] > 0).sum()
        losses = (df['strategy'] < 0).sum()
        sharpe = (df['strategy'].mean() / df['strategy'].std() * np.sqrt(252)) if df['strategy'].std() > 0 else 0
        metrics = {
            'avg_return': float(df['strategy'].mean() * 100),
            'volatility': float(df['strategy'].std() * np.sqrt(252) * 100),
            'max_drawdown': float(self._max_drawdown(equity))
        }
        return BacktestResult(
            pair=pair.upper(),
            trades=int(len(df)),
            win_rate=float(wins / max(wins + losses, 1) * 100),
            total_return_pct=float((equity.iloc[-1] - 1) * 100),
            sharpe=float(sharpe),
            equity_curve=[float(v) for v in equity.tolist()],
            metrics=metrics
        )

    def _max_drawdown(self, equity: pd.Series) -> float:
        rolling_max = equity.cummax()
        drawdown = (equity - rolling_max) / rolling_max
        return drawdown.min()

    # ------------------------------------------------------------------
    # Derivatives pricing
    # ------------------------------------------------------------------
    def price_option(self, spot: float, strike: float, rate: float,
                     time_to_maturity: float, volatility: float) -> OptionPricingResult:
        call = self._black_scholes(spot, strike, rate, time_to_maturity,
                                   volatility, 'call')
        put = self._black_scholes(spot, strike, rate, time_to_maturity,
                                  volatility, 'put')
        greeks = self._calculate_greeks(spot, strike, rate, volatility,
                                        time_to_maturity)
        return OptionPricingResult(
            spot=spot,
            strike=strike,
            maturity=time_to_maturity,
            rate=rate,
            volatility=volatility,
            call_price=float(call),
            put_price=float(put),
            greeks=greeks
        )

    def price_forward(self, spot: float, rate_domestic: float,
                      rate_foreign: float, time_to_maturity: float) -> float:
        return float(spot * math.exp((rate_domestic - rate_foreign) * time_to_maturity))

    def price_future(self, spot: float, carrying_cost: float,
                     time_to_maturity: float) -> float:
        return float(spot * math.exp(carrying_cost * time_to_maturity))

    def price_swap(self, notional: float, fixed_rate: float,
                   float_rate: float, tenor_years: float) -> Dict[str, float]:
        cash_flow = notional * (fixed_rate - float_rate) * tenor_years
        return {
            'notional': notional,
            'fixed_rate': fixed_rate,
            'float_rate': float_rate,
            'net_value': float(cash_flow)
        }

    def _black_scholes(self, spot: float, strike: float, rate: float,
                        time: float, vol: float, option_type: str) -> float:
        if spot <= 0 or strike <= 0 or time <= 0 or vol <= 0:
            return 0.0
        d1 = (math.log(spot / strike) + (rate + 0.5 * vol ** 2) * time) / (vol * math.sqrt(time))
        d2 = d1 - vol * math.sqrt(time)
        if option_type == 'call':
            price = spot * norm.cdf(d1) - strike * math.exp(-rate * time) * norm.cdf(d2)
        else:
            price = strike * math.exp(-rate * time) * norm.cdf(-d2) - spot * norm.cdf(-d1)
        return price

    def _calculate_greeks(self, spot: float, strike: float, rate: float,
                           vol: float, time: float) -> Dict[str, float]:
        if spot <= 0 or strike <= 0 or time <= 0 or vol <= 0:
            return {g: 0.0 for g in ['delta_call', 'delta_put', 'gamma', 'theta', 'vega', 'rho_call', 'rho_put']}
        d1 = (math.log(spot / strike) + (rate + 0.5 * vol ** 2) * time) / (vol * math.sqrt(time))
        d2 = d1 - vol * math.sqrt(time)
        gamma = norm.pdf(d1) / (spot * vol * math.sqrt(time))
        theta_call = (-spot * norm.pdf(d1) * vol / (2 * math.sqrt(time))
                      - rate * strike * math.exp(-rate * time) * norm.cdf(d2))
        theta_put = (-spot * norm.pdf(d1) * vol / (2 * math.sqrt(time))
                     + rate * strike * math.exp(-rate * time) * norm.cdf(-d2))
        vega = spot * norm.pdf(d1) * math.sqrt(time)
        rho_call = strike * time * math.exp(-rate * time) * norm.cdf(d2)
        rho_put = -strike * time * math.exp(-rate * time) * norm.cdf(-d2)
        return {
            'delta_call': float(norm.cdf(d1)),
            'delta_put': float(norm.cdf(d1) - 1),
            'gamma': float(gamma),
            'theta_call': float(theta_call / 365),
            'theta_put': float(theta_put / 365),
            'vega': float(vega / 100),
            'rho_call': float(rho_call / 100),
            'rho_put': float(rho_put / 100)
        }

    def analyze_portfolio(self, positions: List[Dict]) -> PortfolioAnalysis:
        total_notional = 0.0
        delta_equivalent = 0.0
        cash_flows = []
        cumulative_greeks = {k: 0.0 for k in ['delta', 'gamma', 'theta', 'vega', 'rho']}
        for pos in positions:
            ptype = pos.get('type', 'spot')
            notional = float(pos.get('notional', 0))
            direction = 1 if pos.get('direction', 'long') == 'long' else -1
            total_notional += notional
            if ptype == 'forward':
                rate = float(pos.get('forward_rate', 0))
                mark_price = float(pos.get('mark_price', rate))
                pnl = (mark_price - rate) * notional * direction
                cash_flows.append({'type': 'forward', 'pnl': pnl})
                delta_equivalent += direction * notional
            elif ptype == 'option':
                greeks = pos.get('greeks') or self._calculate_greeks(
                    pos.get('spot', 1), pos.get('strike', 1), pos.get('rate', 0.01),
                    pos.get('vol', 0.2), pos.get('time', 0.5)
                )
                cash_flows.append({'type': 'option', 'premium': float(pos.get('premium', 0))})
                delta_equivalent += greeks['delta_call'] * direction * notional
                cumulative_greeks['delta'] += greeks['delta_call'] * direction * notional
                cumulative_greeks['gamma'] += greeks['gamma'] * direction * notional
                cumulative_greeks['theta'] += greeks['theta_call'] * direction * notional
                cumulative_greeks['vega'] += greeks['vega'] * direction * notional
                cumulative_greeks['rho'] += greeks['rho_call'] * direction * notional
            elif ptype == 'swap':
                net_value = float(pos.get('net_value', 0)) * direction
                cash_flows.append({'type': 'swap', 'value': net_value})
            else:  # spot o futuros
                price = float(pos.get('price', 0))
                cash_flows.append({'type': ptype, 'exposure': notional * direction, 'price': price})
                delta_equivalent += direction * notional
        stress_tests = {
            'move_1pct': delta_equivalent * 0.01,
            'move_5pct': delta_equivalent * 0.05
        }
        return PortfolioAnalysis(
            total_notional=float(total_notional),
            delta_equivalent=float(delta_equivalent),
            cash_flows=cash_flows,
            greeks={k: float(v) for k, v in cumulative_greeks.items()},
            stress_tests={k: float(v) for k, v in stress_tests.items()}
        )

    def _resolve_symbol(self, pair: str) -> str:
        """
        Resolver símbolo Yahoo Finance para un par dado.
        """
        if not pair:
            return 'EURUSD=X'
        token = pair.strip()
        if not token:
            return 'EURUSD=X'
        normalized = token.upper().strip()

        if normalized.endswith('=X'):
            return normalized

        if any(ch in token for ch in ['-', '.', '^']):
            return normalized

        cleaned = normalized.replace('/', '')
        if len(cleaned) == 6 and cleaned.isalpha():
            if cleaned in self.FOREX_SYMBOLS:
                return self.FOREX_SYMBOLS[cleaned]
            alias_target = self.FOREX_ALIASES.get(cleaned)
            if alias_target and alias_target in self.FOREX_SYMBOLS:
                return self.FOREX_SYMBOLS[alias_target]
            best_match = self._closest_symbol(cleaned)
            if best_match:
                return self.FOREX_SYMBOLS[best_match]
            return f"{cleaned}=X"

        return normalized

    def _closest_symbol(self, cleaned_symbol: str) -> Optional[str]:
        choices = list(self.FOREX_SYMBOLS.keys())
        matches = get_close_matches(cleaned_symbol, choices, n=1, cutoff=0.6)
        return matches[0] if matches else None

    def _download_market_data(self, symbol: str, base_period: str,
                              base_interval: str) -> Tuple[pd.DataFrame, str, str]:
        """
        Descargar datos usando yfinance.Ticker, ajustando periodos máximos por intervalo.
        """
        ticker = yf.Ticker(symbol)
        attempts: List[Tuple[str, str]] = []
        seen = set()

        def add_attempt(period: Optional[str], interval: Optional[str]):
            if not period or not interval:
                return
            key = (period, interval)
            if key in seen:
                return
            seen.add(key)
            attempts.append(key)

        add_attempt(base_period, base_interval)
        for candidate_period in self._period_candidates_for_interval(base_interval):
            add_attempt(candidate_period, base_interval)

        for alt_interval in self._interval_fallbacks(base_interval):
            for candidate_period in self._period_candidates_for_interval(alt_interval):
                add_attempt(candidate_period, alt_interval)

        for fallback_period in ['1y', '5y', 'max']:
            add_attempt(fallback_period, '1d')

        for period_value, interval_value in attempts:
            cache_key = (symbol, period_value, interval_value)
            cached = self._data_cache.get(cache_key)
            if cached:
                age = time.time() - cached[0]
                if age < self.cache_ttl or self._rate_limit_state.is_active():
                    return cached[1].copy(), period_value, interval_value

            df = self._fetch_history(ticker, symbol, period_value, interval_value)
            if not df.empty:
                self._data_cache[cache_key] = (time.time(), df.copy())
                return df, period_value, interval_value

        return pd.DataFrame(), base_period, base_interval

    def _period_candidates_for_interval(self, interval: str) -> List[str]:
        """
        Retornar periodos sugeridos acorde al intervalo (maneja límites de 1m/5m/15m).
        """
        interval = (interval or '').lower()
        mapping = {
            '1m': ['5d', '7d'],
            '2m': ['5d', '1mo'],
            '5m': ['1mo', '3mo', '6mo'],
            '15m': ['1mo', '3mo', '6mo'],
            '30m': ['3mo', '6mo', '1y'],
            '60m': ['6mo', '1y'],
            '90m': ['6mo', '1y'],
            '1h': ['6mo', '1y'],
            '4h': ['1y', '2y'],
            '1d': ['1y', '5y', 'max']
        }
        return mapping.get(interval, ['6mo', '1y', 'max'])

    def _interval_fallbacks(self, interval: str) -> List[str]:
        """
        Intervals to try when the requested one has no data.
        """
        interval = (interval or '').lower()
        hierarchy = [
            '1m', '2m', '5m', '15m', '30m', '60m', '90m', '1h', '4h', '1d'
        ]
        if interval not in hierarchy:
            return ['1h', '4h', '1d']
        start_index = hierarchy.index(interval)
        return hierarchy[start_index + 1:]

    def _fetch_history(self, ticker: yf.Ticker, symbol: str,
                       period: str, interval: str) -> pd.DataFrame:
        attempts = max(1, self.max_retries)
        wait_time = 1.0
        for attempt in range(attempts):
            if self._rate_limit_state.is_active() and attempt > 0:
                break
            df = self._normalize_df(self._safe_history(ticker, period, interval))
            if not df.empty:
                return df
            df = self._normalize_df(self._safe_download(symbol, period, interval))
            if not df.empty:
                return df
            if attempt < attempts - 1:
                time.sleep(wait_time)
                wait_time *= self.retry_backoff
        return pd.DataFrame()

    def _safe_history(self, ticker: yf.Ticker, period: str, interval: str) -> pd.DataFrame:
        if self._rate_limit_state.is_active():
            return pd.DataFrame()
        try:
            return ticker.history(period=period, interval=interval, raise_errors=True)
        except Exception as exc:
            if is_rate_limit_error(exc):
                self._rate_limit_state.mark(exc)
            return pd.DataFrame()

    def _safe_download(self, symbol: str, period: str, interval: str) -> pd.DataFrame:
        if self._rate_limit_state.is_active():
            return pd.DataFrame()
        try:
            return yf.download(
                symbol,
                period=period,
                interval=interval,
                progress=False,
                raise_errors=True
            )
        except Exception as exc:
            if is_rate_limit_error(exc):
                self._rate_limit_state.mark(exc)
            return pd.DataFrame()

    def _normalize_df(self, df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()
        cleaned = df.copy()
        if isinstance(cleaned.columns, pd.MultiIndex):
            cleaned.columns = cleaned.columns.get_level_values(0)
        return cleaned

    def _generate_fx_sample_data(self, symbol: str, period: str, interval: str) -> pd.DataFrame:
        """
        Generar datos sintéticos cuando yfinance no devuelve información.
        """
        days = self._period_to_days(period)
        minutes_per_interval = self._interval_to_minutes(interval)
        total_minutes = max(days * 1440, minutes_per_interval * 200)
        points = int(max(120, min(5000, total_minutes / minutes_per_interval)))

        freq = self._minutes_to_freq(minutes_per_interval)
        end = pd.Timestamp.utcnow()
        idx = pd.date_range(end=end, periods=points, freq=freq)

        seed = int(hashlib.sha256(symbol.encode()).hexdigest(), 16) & 0xFFFFFFFF
        rng = np.random.default_rng(seed)
        base_price = 0.5 + (seed % 100) / 50
        noise = rng.normal(0, 0.002, size=points)
        close = base_price * np.cumprod(1 + noise)
        open_prices = close * (1 + rng.normal(0, 0.0008, size=points))
        high = np.maximum(open_prices, close) * (1 + rng.uniform(0.0005, 0.005, size=points))
        low = np.minimum(open_prices, close) * (1 - rng.uniform(0.0005, 0.005, size=points))

        df = pd.DataFrame({
            'Open': open_prices,
            'High': high,
            'Low': low,
            'Close': close,
            'Adj Close': close,
            'Volume': rng.integers(1000, 5000, size=points)
        }, index=idx)
        df.index.name = 'Date'
        return df

    def _period_to_days(self, period: str) -> int:
        mapping = {
            '1d': 1,
            '5d': 5,
            '7d': 7,
            '1mo': 30,
            '3mo': 90,
            '6mo': 180,
            '1y': 365,
            '2y': 730,
            '5y': 1825,
            '10y': 3650
        }
        return mapping.get((period or '').lower(), 180)

    def _interval_to_minutes(self, interval: str) -> int:
        mapping = {
            '1m': 1,
            '2m': 2,
            '5m': 5,
            '15m': 15,
            '30m': 30,
            '60m': 60,
            '90m': 90,
            '1h': 60,
            '2h': 120,
            '4h': 240,
            '1d': 1440
        }
        return mapping.get((interval or '').lower(), 60)

    def _minutes_to_freq(self, minutes: int) -> str:
        if minutes >= 1440:
            return 'D'
        if minutes % 60 == 0:
            hours = minutes // 60
            return f'{max(1, hours)}H'
        return f'{max(1, minutes)}T'
