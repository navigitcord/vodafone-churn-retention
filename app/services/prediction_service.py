import joblib
import numpy as np
from app.core.config import MODEL_PATH, CHURN_THRESHOLD
import warnings
from sklearn.exceptions import InconsistentVersionWarning

warnings.filterwarnings(
    "ignore",
    category=InconsistentVersionWarning
)


class PredictionService:
    """
    Handles ML model inference and risk classification.
    """

    def __init__(self):
        self.model = joblib.load(MODEL_PATH)
        print("[MODEL] Loaded successfully")

    def predict(self, customer_df):
        try:
            customer_df = customer_df[self.model.feature_names_in_]
            customer_df = customer_df.copy()

            print("MODEL INPUT SHAPE:", customer_df.shape)
            print("NULL CHECK:", customer_df.isnull().sum().sum())

            churn_prob = self.model.predict_proba(customer_df)[:, 1][0]
            churn_pred = self.model.predict(customer_df)[0]

            return {
                "churn_probability": float(churn_prob),
                "prediction": int(churn_pred),
                "risk_level": "high" if churn_prob >= CHURN_THRESHOLD else "low"
            }

        except Exception as e:
            print("[PREDICTION ERROR]", str(e))
            raise