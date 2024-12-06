from flask import Flask, request, jsonify
from joblib import load
import pandas as pd


pipeline = load('fitted_pipeline.joblib')

app = Flask('spacetitanic_predictor')

def to_dataframe(features):
    
    column_names = [
    "PassengerId", "HomePlanet", "CryoSleep", "Cabin", "Destination", 
    "Age", "VIP", "RoomService", "FoodCourt", "ShoppingMall", 
    "Spa", "VRDeck", "Name"
    ]
    
    # the pipeline requires a Series or DataFrame and not a list
    features_df = pd.DataFrame([features], columns=column_names)
    
    # Ensure the request has the right datatypes
    features_df = features_df.astype({
    "PassengerId" : "object", 
    "HomePlanet" : "object", 
    "CryoSleep" : "object", 
    "Cabin" : "object", 
    "Destination" : "object", 
    "Age" : "float64", 
    "VIP" : "object", 
    "RoomService" : "float64", 
    "FoodCourt" : "float64", 
    "ShoppingMall" : "float64", 
    "Spa" : "float64", 
    "VRDeck" : "float64", 
    "Name" : "object"
    })
    
    return features_df



@app.route('/predict', methods=['POST']) #sets up the /predict endpoint
def predict():
    data = request.json  # Expect JSON with features
    
    features = data['features']
    features_df = to_dataframe(features)

    prediction = pipeline.predict(features_df)
    prediction_list = prediction.tolist() 
    
    return jsonify({'prediction': prediction_list})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True) #not 5000 because it is used in my mac


# to test test using curl
# curl -X POST http://localhost:5001/predict \
    #  -H "Content-Type: application/json" \ #header
#      -d '{"features": ["0001_01", "Europa", false, "B/0/P", "TRAPPIST-1e", 39.0, false, 0.0, 0.0, 0.0, 0.0, 0.0, "Maham Ofracculy"]}' #data
