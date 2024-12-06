import streamlit as st
import requests
import re

header = st.container()

header.title("SpaceTitanic Predictor")
header.write("Enter values to make prediction:")

input_data = st.container()

input_data.write()

features = [
    "PassengerId", "HomePlanet", "CryoSleep", "Cabin", "Destination", 
    "Age", "VIP", "RoomService", "FoodCourt", "ShoppingMall", 
    "Spa", "VRDeck", "Name"
    ] # this order should be maintained

user_input = {}

def validate_pattern(input_text, target=None):
    if target == 'PassengerId':
        return re.match(r'^\d{4}_\d{2}$', input_text) is not None
    elif target == 'Cabin':
        return re.match(r'^[A-Z]/\d/[SP]$', input_text) is not None
    elif target == 'Name':
        return re.match(r'^[A-Z][a-z]+\s[A-Z][a-z]+$', input_text) is not None

        
    
formats = {'PassengerId': 'XXXX_XX e.g. 0002_10',
           'Cabin': '(A-Z)/(0-9)/(S or P)) e.g. B/0/P',
           'Name': 'Name Surname e.g. Don Rutherford'}

for feature in features:
    
    if feature in ['PassengerId', 'Cabin', 'Name']:
        user_input[feature] = input_data.text_input((feature + ' (Use format: ' + formats[feature] + ')'), key=feature)
        
        if user_input[feature]:
            if not validate_pattern(user_input[feature], feature):
                st.error(f"Invalid format for {feature}. Please use the format {formats[feature]}].")
            else:
                st.success(f"Valid input for {feature}.")
                
    elif feature == 'HomePlanet':
        user_input[feature] = input_data.selectbox(feature, ('Earth', 'Europa', 'Mars'), index=None, key=feature)
        
    elif feature in ['CryoSleep', 'VIP']:
        user_input[feature] = input_data.selectbox(feature, (True, False), index=None, key=feature)
        
    elif feature == 'Destination':
        user_input[feature] = input_data.selectbox(feature, ('TRAPPIST-1e', '55 Cancri e', 'PSO J318.5-22'), index=None,  key=feature)
    
    elif feature == 'Age':
        user_input[feature] = input_data.slider(feature, 0, 150, 1, key=feature)
        
    else:
        user_input[feature] = input_data.slider(feature, value=0.0, min_value=0.0, max_value=300000.0,  key=feature)
