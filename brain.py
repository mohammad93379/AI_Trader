import tensorflow as tf 
from model_trainer import LOOKBACK_PERIOD
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import os
import joblib 

def estimate_acceleration(current_price, predicted_price, target_entry, target_sell):
    """
    Calculates an 'Acceleration Score' (0-3) based on how much the prediction moves
    the price towards the entry/exit targets.
    """
    
    # محاسبه تغییر قیمت در کندل بعدی
    price_change = predicted_price - current_price
    
    # محاسبه فاصله تا هدف‌ها
    # Dist positive: target is reachable
    dist_to_entry = current_price - target_entry 
    dist_to_sell = target_sell - current_price  

    acceleration_score = 0
    
    # حرکت به سمت هدف ورود (قیمت باید کاهش یابد)
    if dist_to_entry > 0 and price_change < 0:
        # اگر تغییر قیمت بیشتر از ۵۰ درصد فاصله تا هدف باشد
        if abs(price_change) > (dist_to_entry * 0.5): 
             acceleration_score += 1.5
        elif price_change < 0:
             acceleration_score += 1
             
    # حرکت به سمت هدف خروج (قیمت باید افزایش یابد)
    elif dist_to_sell > 0 and price_change > 0:
        if price_change > (dist_to_sell * 0.5): 
             acceleration_score += 1.5
        elif price_change > 0: 
             acceleration_score += 1
             
    # اگر پیش‌بینی قیمت را از هدف دور کند
    if (dist_to_entry > 0 and price_change > 0) or (dist_to_sell > 0 and price_change < 0):
        acceleration_score -= 1
        
    return max(0, min(3, acceleration_score))

def make_decision(history_df, current_price, fundamental_score):
    """
    Predicts future price targets using the trained LSTM model
    and combines it with fundamental score for the final decision.
    """
    
    # Check if model/scaler exist
    if not os.path.exists('model.keras') or not os.path.exists('scaler.pkl'):
        return {
            "immediate_action": "MODEL_ERROR: Model or Scaler not found. Run training process first.",
            "fundamental_score": 0,
            "acceleration_score": 0,
        }
    
    # 1. Load the Model and Scaler
    try:
        model = tf.keras.models.load_model('model.keras')
        scaler = joblib.load('scaler.pkl') 
    except Exception as e:
        return {
            "immediate_action": f"MODEL_ERROR: Failed to load model or scaler: {e}",
            "fundamental_score": 0,
            "acceleration_score": 0,
        }

    # 2. Prepare Data for Prediction
    data = history_df.filter(['Close']).values
    last_lookback_period = data[-LOOKBACK_PERIOD:] 
    
    # Scale the input data for prediction (using the loaded scaler)
    last_lookback_period_scaled = scaler.transform(last_lookback_period) 
    X_test = np.array([last_lookback_period_scaled])
    X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))
    
    # 3. Predict the next price
    predicted_scaled_price = model.predict(X_test, verbose=0)
    predicted_price = scaler.inverse_transform(predicted_scaled_price)[0][0]
    
    # 4. Set Targets based on Prediction and Fundamentals
    fund_multiplier = 1 + (fundamental_score / 15) 
    
    base_target_sell = predicted_price * 1.05 
    base_target_entry = predicted_price * 0.90 
    
    target_sell = base_target_sell * fund_multiplier
    target_entry = base_target_entry / fund_multiplier 

    # NEW: محاسبه امتیاز شتاب
    accel_score = estimate_acceleration(current_price, predicted_price, target_entry, target_sell)
    
    # 5. Determine the IMMEDIATE action
    
    if current_price < target_entry:
        immediate_action = "IMMEDIATE BUY: Price is below the recommended entry target."
    elif current_price > target_sell:
        immediate_action = "IMMEDIATE SELL: Price is above the recommended exit target."
    else:
        immediate_action = "HOLD: Waiting for price to hit predicted targets."

    # Final output structure
    output = {
        "current_price": round(current_price, 2),
        "target_entry": round(target_entry, 2),
        "target_sell": round(target_sell, 2),
        "predicted_price": round(predicted_price, 2),
        "immediate_action": immediate_action,
        "fundamental_score": fundamental_score,
        "acceleration_score": accel_score,
    }
    
    return output