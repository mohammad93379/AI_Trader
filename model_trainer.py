import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf 
from data_loader import get_market_data
from datetime import datetime, timedelta
import joblib 

# Global constant for lookback period
LOOKBACK_PERIOD = 90 

def create_model_data(df):
    """ Scales data and creates input/output sequences for LSTM. """
    
    data = df.filter(['Close']).values
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    
    X_train, y_train = [], []
    
    # Create training sequences (90 time steps history -> 1 future price)
    for i in range(LOOKBACK_PERIOD, len(scaled_data)):
        X_train.append(scaled_data[i-LOOKBACK_PERIOD:i, 0])
        y_train.append(scaled_data[i, 0])
        
    X_train, y_train = np.array(X_train), np.array(y_train)
    X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
    
    return X_train, y_train, scaler # scaler برگردانده می‌شود

def build_and_train_lstm(X_train, y_train, scaler, model_path='model.keras', scaler_path='scaler.pkl'): 
    """ Builds, trains, and saves a simple LSTM model. """
    
    # 1. Build the model.
    model = tf.keras.models.Sequential()
    model.add(tf.keras.layers.LSTM(50, return_sequences=True, input_shape=(X_train.shape[1], 1)))
    model.add(tf.keras.layers.Dropout(0.2))
    model.add(tf.keras.layers.LSTM(50, return_sequences=False))
    model.add(tf.keras.layers.Dropout(0.2))
    model.add(tf.keras.layers.Dense(25))
    model.add(tf.keras.layers.Dense(1)) 
    
    # 2. Compile and Train
    model.compile(optimizer='adam', loss='mean_squared_error')
    
    print("Training LSTM model...")
    # NOTE: اگر می‌خواهید دقت را افزایش دهید، می‌توانید epochs را بیشتر کنید (مثلاً از ۱ به ۵)
    model.fit(X_train, y_train, batch_size=1, epochs=1) 
    
    # 3. Save the model and scaler
    model.save(model_path) 
    joblib.dump(scaler, scaler_path) 
    print(f"Model trained and saved as {model_path}")
    print(f"MinMaxScaler saved as {scaler_path}")
    
    return model

if __name__ == "__main__":
    target_symbol = "BTCIRT" 
    target_resolution = "D"
    
    # 1. Prepare Time Parameters (استفاده از ۳ سال یا ۱۰۹۵ روز)
    to_dt = datetime.now()
    to_dt = to_dt.replace(microsecond=0) 
    from_dt = to_dt - timedelta(days=1095)
    
    to_time = int(to_dt.timestamp())
    from_time = int(from_dt.timestamp())
    
    # 2. Fetch Data
    print(f"Fetching 3 years ({1095} days) of historical data for {target_symbol} to train the model...")
    history_df, _ = get_market_data(target_symbol, target_resolution, from_time, to_time)
    
    if history_df is None or history_df.empty:
        print("ERROR: Failed to fetch sufficient historical data for training. Training aborted.")
    else:
        # 3. Create Sequences and Train
        X_train, y_train, scaler = create_model_data(history_df) 
        
        if X_train.shape[0] < 1:
            print(f"ERROR: Not enough data points after sequence creation (need at least {LOOKBACK_PERIOD} days). Training aborted.")
        else:
            build_and_train_lstm(X_train, y_train, scaler)