import requests
import pandas as pd
import time
from datetime import datetime

# Base URLs for Nobitex APIs (بر اساس آخرین آدرس‌های مشاهده شده در لاگ‌های شما)
# NOTE: اگر همچنان خطای NameResolutionError می‌گیرید، مشکل در این آدرس‌ها نیست، بلکه مشکل شبکه شماست.
HISTORY_URL = "https://apiv2.nobitex.ir/market/udf/history"
ORDERBOOK_URL = "https://apiv2.nobitex.ir/v3/orderbook/all" # استفاده از v3/orderbook/all

def get_market_data(symbol, resolution, from_time, to_time):
    """
    Fetches historical candle data and current market data from Nobitex APIs.
    """
    
    # 1. Fetching Historical Candle Data (UDF History)
    print(f"Fetching historical data for {symbol}...")
    
    history_params = {
        "symbol": symbol,
        "resolution": resolution,
        "from": from_time,
        "to": to_time
    }
    
    history_df = pd.DataFrame()
    fundamental_info = {}
    
    try:
        response = requests.get(HISTORY_URL, params=history_params, timeout=10)
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.RequestException as e:
        print(f"Error fetching history data: {e}")
        return None, None

    # Convert API data to a standard Pandas DataFrame (Candle Data)
    if data.get('s') == 'ok' and 't' in data and len(data['t']) > 0:
        history_df = pd.DataFrame({
            # تاریخ‌ها را برای سازگاری با بقیه کد، به فرمت یونیکس و سپس دیتایم ایندکس می‌کنیم
            'Date': pd.to_datetime(data['t'], unit='s'),
            'Open': data['o'],
            'High': data['h'],
            'Low': data['l'],
            'Close': data['c'],
            'Volume': data['v']
        }).set_index('Date').sort_index()
    else:
        print(f"History data status not OK or empty: {data.get('errmsg', 'No data returned')}")
        # ادامه می‌دهیم تا حداقل Orderbook را بگیریم
        
    # 2. Fetching Current Price Data (v3 Orderbook/all)
    print(f"Fetching current order book for all markets...")
    try:
        response_orderbook = requests.get(ORDERBOOK_URL, timeout=10)
        response_orderbook.raise_for_status()
        orderbook_data = response_orderbook.json()
    except requests.exceptions.RequestException as e:
        print(f"Error fetching orderbook data: {e}")
        # اگر خطا داد، حداقل تاریخچه را برمی‌گردانیم
        return history_df, None
    
    # Extract current price for the specific symbol
    current_price = None
    market_info = orderbook_data.get('markets', {}).get(symbol.lower())
    
    if market_info:
        # استفاده از lastTradePrice یا last price
        last_price = market_info.get('lastTradePrice') or market_info.get('last')
        if last_price:
            current_price = float(last_price)
            
    # Fundamental data (ساده شده)
    fundamental_info = {
        # این مقدار توسط get_fundamental_news لود می‌شود
        "market_cap_irt": 1e15, 
        "last_price": current_price
    }

    return history_df, fundamental_info

def get_fundamental_news(ticker):
    """
    API #3: (Simulated) Fetches news or specific fundamental data (e.g., social sentiment, development activity).
    """
    # در این نسخه فقط یک دیکشنری ساختگی برگردانده می‌شود
    return {
        "sentiment_score": 0.8,
        "sector_trend": "Bullish" # این مقدار در analyzers.py استفاده می‌شود
    }