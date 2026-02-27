import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import joblib
import os

def train_model():
    print("Starting ML Model Training...")
    
    # Check if data exists
    data_path = 'simulated_travel_data.csv'
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found. Creating dummy data...")
        with open(data_path, 'w') as f:
            f.write("route_name,distance_km,hour,day_of_week,actual_duration_minutes\n")
            f.write("Mehuwala,7.0,8,0,22\n")
            f.write("Premnagar,10.0,8,0,28\n")
            f.write("ISBT,8.0,8,0,24\n")
    
    # Load data
    df = pd.read_csv(data_path)
    
    # Features and Target
    # We drop route_name as it's categorical and distance/time are more generalizable here
    X = df[['distance_km', 'hour', 'day_of_week']]
    y = df['actual_duration_minutes']
    
    # Initialize and train model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    # Save model
    model_name = 'eta_prediction_model.joblib'
    joblib.dump(model, model_name)
    print(f"Model trained and saved to {model_name}")

if __name__ == "__main__":
    train_model()
