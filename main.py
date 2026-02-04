from data_loader import get_market_data, get_fundamental_news
from analyzers import fundamental_analysis 
from brain import make_decision
# اکنون LOOKBACK_PERIOD، build_and_train_lstm و create_model_data را وارد می‌کنیم
from model_trainer import build_and_train_lstm, create_model_data, LOOKBACK_PERIOD
import time
from datetime import datetime, timedelta
import os

def run_bot(symbol, resolution):
    print(f"--- Starting Predictive Analysis for {symbol} ---")
    
    # 1. Prepare Time Parameters (استفاده از ۳ سال یا ۱۰۹۵ روز)
    to_dt = datetime.now()
    to_dt = to_dt.replace(microsecond=0) 
    from_dt = to_dt - timedelta(days=1095) # ۳ سال داده آموزشی
    
    to_time = int(to_dt.timestamp())
    from_time = int(from_dt.timestamp())
    
    # 2. Fetch Data
    history_df, fundamental_info = get_market_data(symbol, resolution, from_time, to_time)
    
    if history_df is None or history_df.empty or fundamental_info is None:
        print("Analysis stopped: Failed to fetch historical data or fundamental info.")
        return
    
    # --- MODEL TRAINING CHECK ---
    MODEL_PATH = 'model.keras'
    SCALER_PATH = 'scaler.pkl' # NEW: مسیر اسکالر
    
    # آموزش زمانی لازم است که یکی از فایل‌ها (مدل یا اسکالر) وجود نداشته باشد
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        print("\n--- MODEL TRAINING REQUIRED: Building LSTM Model ---")
        
        if len(history_df) < LOOKBACK_PERIOD:
             print(f"ERROR: Not enough data points to train (need > {LOOKBACK_PERIOD} days). Aborting training.")
             return
             
        # FIX: scaler را برای ذخیره شدن، دریافت می‌کنیم
        X_train, y_train, scaler = create_model_data(history_df)
        
        # FIX: scaler را به تابع آموزش پاس می‌دهیم
        build_and_train_lstm(X_train, y_train, scaler) 
        print("--------------------------------------------------\n")
    else:
        print("Model and Scaler already exist. Skipping training and loading saved files.")
    # ------------------------------------
    
    # 3. Prepare Inputs for Prediction
    news_data = get_fundamental_news(symbol)
    
    # Get safe current price
    current_price = fundamental_info.get('last_price') 
    if current_price is None:
        current_price = history_df['Close'].iloc[-1]
        print(f"Warning: Current price not found in order book. Using last Close price: {round(current_price, 2)}")
    
    # Calculate fundamental score
    fund_score = fundamental_analysis(fundamental_info, news_data) 
    
    # 4. Run Predictive Brain
    final_output = make_decision(history_df, current_price, fund_score)
    
    # 5. Print New Output Structure
    if "MODEL_ERROR" in final_output.get("immediate_action", ""):
        print(final_output["immediate_action"])
        return

    print("\n" + "="*50)
    print(f"🤖 AI TRADER PREDICTIVE ANALYSIS for {symbol}")
    print("="*50)
    print(f"Current Market Price: {final_output['current_price']} (IRT)")
    print(f"Future Price Prediction (Next Candle Close): {final_output['predicted_price']} (IRT)")
    print("-" * 50)
    print(f"🎯 RECOMMENDED TARGET BUY PRICE (ENTRY): {final_output['target_entry']} (IRT)")
    print(f"🎯 RECOMMENDED TARGET SELL PRICE (EXIT): {final_output['target_sell']} (IRT)")
    print("-" * 50)
    print(f"🔥 IMMEDIATE ACTION: {final_output['immediate_action']}")
    print(f"📈 Fundamental Score: {final_output['fundamental_score']} / 3")
    print("="*50 + "\n")

if __name__ == "__main__":
    target_symbol = "BTCIRT" 
    target_resolution = "D"
    
    run_bot(target_symbol, target_resolution)