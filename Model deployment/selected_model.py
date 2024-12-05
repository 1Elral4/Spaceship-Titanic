import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import  RobustScaler, OneHotEncoder, FunctionTransformer, OrdinalEncoder
from sklearn.impute import KNNImputer
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier

from joblib import dump, load


sp_train = pd.read_csv('data/train.csv')


# Custom transformer to drop rows with missing values
class DropUnneededFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self  # Nothing to fit

    def transform(self, X, y=None):
        X_copy = X.copy()
        X_copy = X_copy.drop(['PassengerId','Name'], axis=1)
        
        if 'Transported' in X_copy.columns:
            return X_copy.drop(['Transported'], axis=1)
        else:
            return X_copy

# Custom transformer that converts the Cabin feature
class CabinTransformer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # Split the 'Cabin' column into deck and deck_side
        cabin_split = X['Cabin'].str.split('/', expand=True)
        
        # Rename columns
        cabin_split.columns = ['Cabin__deck', 'Cabin__other', 'Cabin__deck_side']
        
        # Select deck and deck_side
        cabin_split = cabin_split.iloc[:, [0, 2]]  # Selecting only the first and third columns

        # Join the new columns with the original df
        X = X.join(cabin_split)
        
        # Drop the original 'Cabin' column
        X = X.drop(columns=['Cabin'])
        
        return X


# Round to the nearest unit
def round_to_nearest_unit(X):
    return np.round(X) 


# The order of the features in the list and on the list are really important
cat_binary = ['VIP', 'Cabin__deck_side']
cat_ordinal = []
cat_nominal = ['HomePlanet', 'Destination', 'Cabin__deck']
cat = cat_binary + cat_ordinal + cat_nominal
num = ['Age', 'RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
all_feats = cat + num

# For SequentialFeatureSelector
knn = KNeighborsClassifier(algorithm= 'auto', leaf_size= 2, n_neighbors= 25, weights= 'uniform') # with 9 features in feature_selector


# Sequential Feature Selector for backward selection with 10 features
feature_selector = SequentialFeatureSelector(
    estimator=knn, 
    n_features_to_select=12,
    direction='backward',
    scoring='roc_auc',
    n_jobs=11,      
    cv=5
)

# index of all categorical features within al the features
cat_indices = [all_feats.index(feature) for feature in cat]
# index of categorical nominal features within all the features
cat_nominal_indices = [all_feats.index(feature) for feature in cat_nominal]



preprocessing_pipeline = Pipeline([
    
    # Step 1: Feature engineering
    ('cabin_transformer', CabinTransformer()),
    ('drop_unneeded', DropUnneededFeatures()),
    
    
    # Step 2 Encode and Scale
    ('preprocessor', ColumnTransformer([
        ('cat', OrdinalEncoder(), cat), #encoding the categorical features so that we can use them with knn imputer to predict the missing values
        ('num', RobustScaler(), num)
    ])),
    
    # Step 3: Impute missing values
    ('imputer', KNNImputer(n_neighbors=25)),
    
    # Step 4: Round the predicted values for missing categorical feature values
    ('rounder', ColumnTransformer([
        ('rounder', FunctionTransformer(round_to_nearest_unit, validate=False), cat_indices),  # round the values because these are categorical features and KNN outputs a float
    ], remainder='passthrough')),
    
    # Step 5: Encode the categorical nominal features
    ('onehot', ColumnTransformer([
        ('onehot_encoder', OneHotEncoder(sparse_output=False), cat_nominal_indices)  # encode the categorical nominal
    ], remainder='passthrough')),
    
    # Step 6: Feature selection
    ('feature_selection', feature_selector)
    
])

# Define the ML model
gbc = GradientBoostingClassifier(random_state=42, learning_rate= 0.01, max_depth= 7, max_features= 'log2', n_estimators= 500, subsample= 0.5)  # with 12 features in feature_selector


full_pipeline = Pipeline([
    ('preprocessing', preprocessing_pipeline),
    # Step 7: Classifier
    ('classifier', gbc)
])


# Fit the pipeline
full_pipeline.fit(sp_train, sp_train['Transported'])


# Save the trained pipeline
dump(full_pipeline, 'fitted_pipeline.joblib')
