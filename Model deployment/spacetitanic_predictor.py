from flask import Flask, request, jsonify
from joblib import load


pipeline = load('fitted_pipeline.joblib')