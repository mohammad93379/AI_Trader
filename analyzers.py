import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def calculate_RSI(df, periods=14):
    """ Calculates the Relative Strength Index (RSI). """
    close_delta = df['Close'].diff()
    # Up and Down movements
    up = close_delta.clip(lower=0)
    down = -1 * close_delta.clip(upper=0)
    # EWM (Exponential Weighted Moving Average)
    ma_up = up.ewm(com=periods - 1, adjust=True, min_periods=periods).mean()
    ma_down = down.ewm(com=periods - 1, adjust=True, min_periods=periods).mean()
    rsi = ma_up / ma_down
    rsi = 100 - (100 / (1 + rsi))
    return rsi

def technical_analysis(history_df):
    """ 
    Calculates a Technical Score (0-3) based on RSI and Moving Average.
    """
    # نیاز به حداقل ۲۰ روز داده برای MA20
    if history_df.empty or len(history_df) < 20:
        return 0
        
    score = 0
    
    # 1. RSI Score (14-day)
    history_df['RSI'] = calculate_RSI(history_df)
    current_rsi = history_df['RSI'].iloc[-1]
    
    # Strong Buy (Oversold)
    if current_rsi < 35: 
        score += 1.5
    # Slight penalty for Overbought
    elif current_rsi > 65: 
        score -= 0.5 
    
    # 2. Moving Average Score (20-day)
    history_df['MA20'] = history_df['Close'].rolling(window=20).mean()
    current_close = history_df['Close'].iloc[-1]
    current_ma20 = history_df['MA20'].iloc[-1]
    
    # Price above MA20 is bullish
    if current_close > current_ma20:
        score += 1.5
    else:
        score += 0 
        
    # Ensure score is between 0 and 3
    return round(max(0, min(3, score)), 1)


def fundamental_analysis(fundamental_info, news_data):
    """ Calculates a basic Fundamental Score (0-3). """
    score = 0
    
    # 1. Volume/Activity Score
    # اگر قیمت لحظه‌ای وجود دارد، بازار فعال است
    if fundamental_info and fundamental_info.get('last_price'):
        score += 1 
    
    # 2. News/Trend Score (اصلاح شده برای کار با دیکشنری)
    sector_trend = news_data.get("sector_trend", "Neutral")
    
    if sector_trend and "bullish" in sector_trend.lower(): 
        score += 1
    
    # 3. Market Cap/Size Score
    if fundamental_info and fundamental_info.get('market_cap_irt', 0) > 1e14:
         score += 1
         
    return score