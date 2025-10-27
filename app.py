import streamlit as st
import pandas as pd
import numpy as np
import folium
from streamlit_folium import folium_static
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
import pickle
from city_coordinates import CITY_COORDINATES
from folium.plugins import MousePosition

st.set_page_config(page_title="AQI Prediction", layout="wide")

def load_data():
    try:
        df = pd.read_csv('aqi_data.csv')
        
        df['Latitude'] = df['City'].map(lambda x: CITY_COORDINATES.get(x, {}).get('lat'))
        df['Longitude'] = df['City'].map(lambda x: CITY_COORDINATES.get(x, {}).get('lon'))
        
        df = df.dropna(subset=['Latitude', 'Longitude'])
        
        features = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3', 'AQI']
        for feature in features:
            df[feature] = df[feature].fillna(df[feature].median())
        
        df = df.sort_values('Date').groupby('City').last().reset_index()
        
        return df
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None

def train_model(df):
    features = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3']
    X = df[features].copy()  
    y = df['AQI'].copy()
    
    for feature in features:
        X[feature] = X[feature].fillna(X[feature].median())
    y = y.fillna(y.median())
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_scaled, y)
    model.fit(X_scaled, y)
    
    with open('model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    return model, scaler

def get_color(aqi):
    if aqi <= 50:
        return 'green'  # Good
    elif aqi <= 100:
        return 'yellow'  # Moderate
    elif aqi <= 150:
        return 'orange'  # Unhealthy for Sensitive Groups
    elif aqi <= 200:
        return 'red'  # Unhealthy
    elif aqi <= 300:
        return 'purple'  # Very Unhealthy
    else:
        return 'darkred'  # Hazardous

def main():
    
    df = load_data()
    if df is None:
        return
    
    try:
        with open('model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
    except:
        model, scaler = train_model(df)
    
    col1, col2 = st.columns([2, 1])
    
    with col2:
        st.subheader("Enter New City Data")
        new_city = st.text_input("City Name")
        new_lat = st.number_input("Latitude", -90.0, 90.0, 0.0)
        new_lon = st.number_input("Longitude", -180.0, 180.0, 0.0)
        new_pm25 = st.number_input("PM2.5", 0.0, 1000.0, 0.0)
        new_pm10 = st.number_input("PM10", 0.0, 1000.0, 0.0)
        new_no2 = st.number_input("NO2", 0.0, 1000.0, 0.0)
        new_so2 = st.number_input("SO2", 0.0, 1000.0, 0.0)
        new_co = st.number_input("CO", 0.0, 100.0, 0.0)
        new_o3 = st.number_input("O3", 0.0, 1000.0, 0.0)
        
        if st.button("Predict AQI"):
            new_data = np.array([[new_pm25, new_pm10, new_no2, new_so2, new_co, new_o3]])
            new_data_scaled = scaler.transform(new_data)
            predicted_aqi = model.predict(new_data_scaled)[0]
            
            new_row = pd.DataFrame({
                'City': [new_city],
                'Latitude': [new_lat],
                'Longitude': [new_lon],
                'PM2.5': [new_pm25],
                'PM10': [new_pm10],
                'NO2': [new_no2],
                'SO2': [new_so2],
                'CO': [new_co],
                'O3': [new_o3],
                'AQI': [predicted_aqi]
            })
            df = pd.concat([df, new_row], ignore_index=True)
    
    with col1:
        st.subheader("AQI Map")
        m = folium.Map(location=[df['Latitude'].mean(), df['Longitude'].mean()],
                      zoom_start=4)
        
        formatter = "function(num) {return L.Util.formatNum(num, 5) + '° ';};"
        MousePosition(
            position='topright',
            separator=' | ',
            empty_string='NaN',
            lng_first=False,
            num_digits=5,
            prefix='Coordinates: ',
            lat_formatter=formatter,
            lng_formatter=formatter
        ).add_to(m)
        
        for idx, row in df.iterrows():
            folium.CircleMarker(
                location=[row['Latitude'], row['Longitude']],
                radius=10,
                popup=f"""
                <b>{row['City']}</b><br>
                Coordinates: ({row['Latitude']:.4f}, {row['Longitude']:.4f})<br>
                AQI: {row['AQI']:.2f}<br>
                PM2.5: {row['PM2.5']:.2f}<br>
                PM10: {row['PM10']:.2f}<br>
                NO2: {row['NO2']:.2f}<br>
                SO2: {row['SO2']:.2f}<br>
                CO: {row['CO']:.2f}<br>
                O3: {row['O3']:.2f}
                """,
                tooltip=f"{row['City']} ({row['Latitude']:.4f}, {row['Longitude']:.4f})",  # This shows on hover
                color=get_color(row['AQI']),
                fill=True,
                fill_color=get_color(row['AQI'])
            ).add_to(m)
        
        folium_static(m)
        
        st.markdown("""
        ### AQI Legend
        - 🟢 0-50: Good
        - 🟡 51-100: Moderate
        - 🟠 101-150: Unhealthy for Sensitive Groups
        - 🔴 151-200: Unhealthy
        - 🟣 201-300: Very Unhealthy
        - 🟤 >300: Hazardous
        """)

if __name__ == "__main__":
    main()