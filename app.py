import streamlit as st
import os
from datetime import datetime, timedelta
# وارد کردن منطق اصلی برنامه
from data_loader import get_market_data, get_fundamental_news
from analyzers import fundamental_analysis 
from brain import make_decision
from model_trainer import LOOKBACK_PERIOD, create_model_data, build_and_train_lstm

# 1. تعریف کش برای عملیات سنگین (مانند بارگذاری داده‌ها)
@st.cache_data(show_spinner="در حال دریافت داده‌های تاریخی (۳ سال)...")
def fetch_and_prepare_data(symbol, resolution):
    """Fetches historical and fundamental data and caches it."""
    to_dt = datetime.now()
    from_dt = to_dt - timedelta(days=1095) # 3 سال
    to_time = int(to_dt.timestamp())
    from_time = int(from_dt.timestamp())
    
    history_df, fundamental_info = get_market_data(symbol, resolution, from_time, to_time)
    
    return history_df, fundamental_info

# 2. تعریف کش برای منابع (مانند مدل TensorFlow)
@st.cache_resource(show_spinner="آموزش یا بارگذاری مدل LSTM...")
def train_or_load_model(history_df):
    """Trains the model if it doesn't exist, or ensures it is loaded and ready."""
    MODEL_PATH = 'model.keras'
    SCALER_PATH = 'scaler.pkl'
    
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        st.warning("مدل و اسکالر موجود نیستند. در حال آموزش مدل جدید...")
        
        if len(history_df) < LOOKBACK_PERIOD:
             st.error(f"خطا: داده کافی برای آموزش مدل وجود ندارد (حداقل {LOOKBACK_PERIOD} روز نیاز است).")
             return False
             
        # این تابع مدل و اسکالر را ذخیره می‌کند
        X_train, y_train, scaler = create_model_data(history_df)
        build_and_train_lstm(X_train, y_train, scaler)
        st.success("آموزش مدل با موفقیت انجام و ذخیره شد.")
    
    # اگر آموزش موفقیت‌آمیز بود یا قبلا وجود داشت
    return True

def run_streamlit_app():
    
    # --- ۱. تنظیمات اولیه UI ---
    st.set_page_config(page_title="🤖 AI Trader BTC/IRT", layout="wide")
    st.title("🤖 تحلیلگر هوش مصنوعی بازار BTC/IRT")
    
    # نمایش تاریخ امروز
    today_date = datetime.now().strftime("%Y/%m/%d - %H:%M:%S")
    st.subheader(f"📅 تاریخ و زمان تحلیل: {today_date}")
    
    st.markdown("---")
    
    symbol = "BTCIRT"
    resolution = "D"
    
    # --- ۲. بارگذاری داده و آموزش مدل ---
    history_df, fundamental_info = fetch_and_prepare_data(symbol, resolution)
    
    if history_df is None or history_df.empty or fundamental_info is None:
        st.error("خطا: نتوانستیم داده‌های بازار را بارگذاری کنیم. لطفاً اتصال اینترنت یا API را بررسی کنید.")
        return
        
    # مدل را آموزش می‌دهد یا لود می‌کند
    if not train_or_load_model(history_df):
        return # توقف در صورت شکست آموزش

    # --- ۳. اجرای منطق تصمیم‌گیری ---
    with st.spinner("در حال محاسبه پیش‌بینی‌ها و تعیین استراتژی..."):
        
        # دریافت قیمت لحظه‌ای
        current_price = fundamental_info.get('last_price') 
        if current_price is None:
            current_price = history_df['Close'].iloc[-1]

        # تحلیل فاندامنتال
        news_data = get_fundamental_news(symbol)
        fund_score = fundamental_analysis(fundamental_info, news_data) 

        # اجرای تصمیم نهایی
        final_output = make_decision(history_df, current_price, fund_score)
    
    if "MODEL_ERROR" in final_output.get("immediate_action", ""):
        st.error(final_output["immediate_action"])
        return
        

    # --- ۴. نمایش نتایج در قالب Streamlit ---
    
    # نمایش قیمت لحظه‌ای و پیش‌بینی
    col1, col2, col3, col4 = st.columns(4)
    
    col1.metric("📈 قیمت لحظه‌ای بازار", f"{final_output['current_price']:,.0f} IRT")
    col2.metric("🔮 پیش‌بینی کندل بعدی", f"{final_output['predicted_price']:,.0f} IRT")
    
    # نمایش اهداف
    col3.metric("🎯 هدف ورود (BUY)", f"{final_output['target_entry']:,.0f} IRT")
    col4.metric("🎯 هدف خروج (SELL)", f"{final_output['target_sell']:,.0f} IRT")
    
    st.markdown("---")
    
    # نمایش اقدام و امتیاز
    st.subheader("🔥 اقدام پیشنهادی")
    
    action_text = final_output['immediate_action']
    if "BUY" in action_text:
        st.success(action_text) 
    elif "SELL" in action_text:
        st.error(action_text) 
    else:
        st.info(action_text) 
        
    # NEW: نمایش امتیازهای تحلیلی
    st.subheader("📊 امتیازهای تحلیلی")

    col_scores_1, col_scores_2 = st.columns(2)
    
    col_scores_1.metric("📈 امتیاز فاندامنتال (۰-۳)", f"{final_output['fundamental_score']} / 3")
    
    # نمایش تخمین زمان
    accel_score = final_output.get('acceleration_score', 0)
    
    if accel_score >= 2.5:
        time_estimate = "🚀 خیلی سریع (احتمالاً در ۱-۳ کندل بعدی)"
    elif accel_score >= 1.5:
        time_estimate = "⏱️ سریع (احتمالاً در ۳-۷ کندل بعدی)"
    elif accel_score >= 0.5:
        time_estimate = "🐌 متوسط (ممکن است بیشتر طول بکشد)"
    else:
        time_estimate = "❌ نامشخص / شتاب منفی (پیش‌بینی قیمت را دور می‌کند)"
        
    
    st.markdown("---")
    
    # نمودار قیمت (نمایش یک سال آخر)
    if not history_df.empty:
        st.subheader("نمودار قیمت بسته شدن (Historical Close Price)")
        st.line_chart(history_df['Close'].tail(365)) 

if __name__ == "__main__":
    run_streamlit_app()