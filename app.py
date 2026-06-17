import streamlit as st
import joblib
import numpy as np
import pandas as pd
from custom_transformers import DateTransformer, DiffTransformer

# 1. Page Configuration
st.set_page_config(
    page_title="Australia Rain Predictor", 
    page_icon="🌧️", 
    layout="centered"
)

# 2. Load the Model
@st.cache_resource
def load_model():
    return joblib.load('weather_lgbm_pipeline.pkl')
try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file not found.")
    st.stop()
except Exception as e:
    st.error(f"Failed to load model: {e}")
    st.stop()

# 3. App Header and Layout
st.title("🌧️ Australia Rain Tomorrow Predictor")
st.markdown("""
Enter today's weather conditions below to predict whether it will rain tomorrow. The model uses historical weather data and machine learning to provide accurate predictions.
""")
st.write("---")

# 4. Input Features Setup (Sidebar)
st.sidebar.header(" Today\'s Weather Observations")

with st.sidebar.expander("📅 Core Details", expanded=True):
    date_input = st.date_input("Date", value=pd.to_datetime("2026-06-17"))

    location_input = st.selectbox(
        "Location",
        options=[
    'Albury', 'BadgerysCreek', 'Cobar', 'CoffsHarbour', 'Moree', 'Newcastle', 
    'NorahHead', 'NorfolkIsland', 'Penrith', 'Richmond', 'Sydney', 'SydneyAirport', 
    'WaggaWagga', 'Williamtown', 'Wollongong', 'Canberra', 'Tuggeranong', 
    'MountGinini', 'Ballarat', 'Bendigo', 'Sale', 'MelbourneAirport', 'Melbourne', 
    'Mildura', 'Nhil', 'Portland', 'Watsonia', 'Dartmoor', 'Brisbane', 'Cairns', 
    'GoldCoast', 'Townsville', 'Adelaide', 'MountGambier', 'Nuriootpa', 'Woomera', 
    'Albany', 'Witchcliffe', 'PearceRAAF', 'PerthAirport', 'Perth', 'SalmonGums', 
    'Walpole', 'Hobart', 'Launceston', 'AliceSprings', 'Darwin', 'Katherine', 'Uluru'
]
    )

    rain_today_input = st.selectbox("Did it rain today? (Rainfall > 1mm)", options=["No", "Yes"])

with st.sidebar.expander("🌡️ Temperature & Moisture", expanded=False):
    min_temp = st.slider("Min Temperature (°C)", -5.0, 45.0, 12.0)
    max_temp = st.slider("Max Temperature (°C)", 0.0, 50.0, 22.0)
    humidity_9am = st.slider("Humidity at 9am (%)", 0.0, 100.0, 32.0)
    humidity_3pm = st.slider("Humidity at 3pm (%)", 0.0, 100.0, 52.0)
    temp_9am = st.slider("Temperature at 9am (°C)", -5.0, 45.0, 15.0)
    temp_3pm = st.slider("Temperature at 3pm (°C)", -5.0, 50.0, 20.0)
    rainfall = st.number_input("Rainfall Today (mm)", min_value=0.0, max_value=400.0, value=0.0)

with st.sidebar.expander("💨 Barometric Pressure & Wind", expanded=False):
    pressure_9am = st.number_input("Pressure at 9am (hPa)", min_value=900.0, max_value=1050.0, value=1015.0)
    pressure_3pm = st.number_input("Pressure at 3pm (hPa)", min_value=900.0, max_value=1050.0, value=1012.0)
    wind_gust_speed = st.slider("Wind Gust Speed (km/h)", 0.0, 150.0, 40.0)
    wind_speed_9am = st.slider("Wind Speed 9am (km/h)", 0.0, 100.0, 15.0)
    wind_speed_3pm = st.slider("Wind Speed 3pm (km/h)", 0.0, 100.0, 20.0)
    wind_directions = [
    "N", "NNE", "NE", "ENE",
    "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW",
    "W", "WNW", "NW", "NNW"
]
    wind_gust_dir = st.selectbox("Wind Gust Direction", wind_directions)
    wind_dir_9am = st.selectbox("Wind Direction 9am", wind_directions)
    wind_dir_3pm = st.selectbox("Wind Direction 3pm", wind_directions)

with st.sidebar.expander("☀️ Environmental Factors (Optional)", expanded=False):
    # Pass np.nan if user leaves default to test Imputer functionality
    evap_check = st.checkbox("Include Evaporation Data?", value=False)
    evaporation = st.slider("Evaporation (mm)", 0.0, 30.0, 4.0) if evap_check else np.nan
    sun_check = st.checkbox("Include Sunshine Data?", value=False)
    sunshine = st.slider("Sunshine (hours)", 0.0, 16.0, 8.0) if sun_check else np.nan
    cloud_9am = st.slider("Cloud Cover 9am (Oktas)", 0.0, 9.0, 4.0)
    cloud_3pm = st.slider("Cloud Cover 3pm (Oktas)", 0.0, 9.0, 4.0)

# SUBMIT BUTTON
submit_button = st.sidebar.button(
    "🚀 Generate Weather Forecast",
    width="stretch"
)

# Coordinates dictionary for core Australian cities to power the interactive UI map
LOCATION_COORDS = {
    "Albury": {"lat": -36.0737, "lon": 146.9135},
    "BadgerysCreek": {"lat": -33.8890, "lon": 150.7280},
    "Cobar": {"lat": -31.4989, "lon": 145.8344},
    "CoffsHarbour": {"lat": -30.2963, "lon": 153.1135},
    "Moree": {"lat": -29.4628, "lon": 149.8416},
    "Newcastle": {"lat": -32.9283, "lon": 151.7817},
    "NorahHead": {"lat": -33.2830, "lon": 151.5660},
    "NorfolkIsland": {"lat": -29.0408, "lon": 167.9547},
    "Penrith": {"lat": -33.7511, "lon": 150.6942},
    "Richmond": {"lat": -33.6000, "lon": 150.7500},
    "Sydney": {"lat": -33.8688, "lon": 151.2093},
    "SydneyAirport": {"lat": -33.9461, "lon": 151.1772},
    "WaggaWagga": {"lat": -35.1082, "lon": 147.3598},
    "Williamtown": {"lat": -32.7940, "lon": 151.8420},
    "Wollongong": {"lat": -34.4278, "lon": 150.8931},

    "Canberra": {"lat": -35.2809, "lon": 149.1300},
    "Tuggeranong": {"lat": -35.4244, "lon": 149.0925},
    "MountGinini": {"lat": -35.5290, "lon": 148.7720},

    "Ballarat": {"lat": -37.5622, "lon": 143.8503},
    "Bendigo": {"lat": -36.7570, "lon": 144.2794},
    "Sale": {"lat": -38.1109, "lon": 147.0684},
    "MelbourneAirport": {"lat": -37.6690, "lon": 144.8410},
    "Melbourne": {"lat": -37.8136, "lon": 144.9631},
    "Mildura": {"lat": -34.1855, "lon": 142.1625},
    "Nhil": {"lat": -36.3333, "lon": 141.6500},
    "Portland": {"lat": -38.3462, "lon": 141.6026},
    "Watsonia": {"lat": -37.7110, "lon": 145.0830},
    "Dartmoor": {"lat": -37.9140, "lon": 141.2730},

    "Brisbane": {"lat": -27.4705, "lon": 153.0260},
    "Cairns": {"lat": -16.9186, "lon": 145.7781},
    "GoldCoast": {"lat": -28.0167, "lon": 153.4000},
    "Townsville": {"lat": -19.2590, "lon": 146.8169},

    "Adelaide": {"lat": -34.9285, "lon": 138.6007},
    "MountGambier": {"lat": -37.8280, "lon": 140.7820},
    "Nuriootpa": {"lat": -34.4690, "lon": 138.9970},
    "Woomera": {"lat": -31.1999, "lon": 136.8250},

    "Albany": {"lat": -35.0269, "lon": 117.8839},
    "Witchcliffe": {"lat": -34.0260, "lon": 115.1010},
    "PearceRAAF": {"lat": -31.6670, "lon": 116.0170},
    "PerthAirport": {"lat": -31.9406, "lon": 115.9668},
    "Perth": {"lat": -31.9505, "lon": 115.8605},
    "SalmonGums": {"lat": -32.9810, "lon": 121.6420},
    "Walpole": {"lat": -34.9770, "lon": 116.7330},

    "Hobart": {"lat": -42.8821, "lon": 147.3272},
    "Launceston": {"lat": -41.4332, "lon": 147.1441},

    "AliceSprings": {"lat": -23.6980, "lon": 133.8807},
    "Darwin": {"lat": -12.4634, "lon": 130.8456},
    "Katherine": {"lat": -14.4650, "lon": 132.2630},
    "Uluru": {"lat": -25.3444, "lon": 131.0369}
}


if submit_button:
    # 1. Structure the user inputs into a Pandas DataFrame exactly how the model expects it
    user_data = {
    'Date': [str(date_input)],
    'Location': [location_input],
    'MinTemp': [min_temp],
    'MaxTemp': [max_temp],
    'Rainfall': [rainfall],
    'Evaporation': [evaporation],
    'Sunshine': [sunshine],
    'WindGustDir': [wind_gust_dir],
    'WindGustSpeed': [wind_gust_speed],
    'WindDir9am': [wind_dir_9am],
    'WindDir3pm': [wind_dir_3pm],
    'WindSpeed9am': [wind_speed_9am],
    'WindSpeed3pm': [wind_speed_3pm],
    'Humidity9am': [humidity_9am],
    'Humidity3pm': [humidity_3pm],
    'Pressure9am': [pressure_9am],
    'Pressure3pm': [pressure_3pm],
    'Cloud9am': [cloud_9am],
    'Cloud3pm': [cloud_3pm],
    'Temp9am': [temp_9am],
    'Temp3pm': [temp_3pm],
    'RainToday': [rain_today_input]
}

    input_df = pd.DataFrame(user_data)


    try:
       rain_probability = model.predict_proba(input_df)[0, 1]
    except Exception as e:
       st.error(f"Prediction Error: {e}")
       st.stop()

    decision_threshold = 0.45

    # 3. Display Metrics Summary Grid
    st.subheader("📊 Current Observation Analysis")
    m_col1, m_col2, m_col3 = st.columns(3)
    
    with m_col1:
        st.metric(label="Calculated Rain Probability", value=f"{rain_probability * 100:.1f}%")
        st.progress(float(rain_probability))
        confidence = max(rain_probability, 1 - rain_probability)
        st.caption(f"Model confidence: {confidence:.1%}")
    with m_col2:
        st.metric(label="Diurnal Temperature Swing", value=f"{max_temp - min_temp:.1f} °C")
    with m_col3:
        st.metric(label="Pressure Drop (9am to 3pm)", value=f"{pressure_9am - pressure_3pm:.1f} hPa")

    st.write("---")

    # 4. Display Final Verdict Panels alongside a visual map
    col_left, col_right = st.columns([1.5, 1])

    with col_left:
        if rain_probability >= decision_threshold:
            st.error(f"### 🌧️ Prediction: It is likely to rain tomorrow!")
            st.markdown(f"The model calculated a probability of **{rain_probability * 100:.1f}%**, which is above the baseline threshold.")
        else:
            st.success(f"### ☀️ Prediction: Clear skies tomorrow!")
            st.markdown(f"The model calculated a probability of **{rain_probability * 100:.1f}%**, meaning rain is unlikely.")
            

    with col_right:
        # If the chosen location exists in our map dictionary, display a mini interactive map
        if location_input in LOCATION_COORDS:
            st.markdown(f"**Target Station Region:** {location_input}")
            map_df = pd.DataFrame([LOCATION_COORDS[location_input]])
            st.map(map_df, width="stretch")
        else:
            st.caption(f"📍 Station location '{location_input}' is active. (Map preview unavailable for this specific rural station)")

else:
    # Initial placeholder message before hitting the submit button
    st.info("👈 Use the sidebar panel to configure today's weather data, then click **Generate Weather Forecast**.")
