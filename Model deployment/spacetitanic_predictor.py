from flask import Flask, request, jsonify
from joblib import load


pipeline = load('Model deployment/fitted_pipeline.joblib')
