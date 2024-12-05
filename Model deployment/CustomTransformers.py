from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np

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
