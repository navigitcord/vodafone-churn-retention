from app.services.prediction_service import PredictionService
from app.services.generation_service import GenerationService
from app.core.config import CHURN_THRESHOLD
import copy
import traceback



class RetentionService:
    """
    Orchestrates ML prediction + GenAI + business decisioning.
    This is the core "brain" of the retention engine.
    """

    def __init__(self):
        self.prediction_service = PredictionService()
        self.generation_service = GenerationService()

    # ---------------------------
    # MAIN ORCHESTRATION METHOD
    # ---------------------------
    async def evaluate_customer(self, customer_id: str, customer_df: object):
        """
        End-to-end flow:
        ML prediction → decision → optional GenAI generation
        """
        # debug-state
        print("DEBUG DF SHAPE:", customer_df.shape)
        # print("DEBUG NULLS:\n", customer_df.isnull().sum())
        # print("DEBUG COLUMNS:\n", customer_df.columns)
        print("DEBUG SAMPLE ROW:\n", customer_df.iloc[0])
        customer_df = copy.deepcopy(customer_df)

        try:
            # Step 1: ML Prediction
            prediction_result = self.prediction_service.predict(customer_df)

            churn_prob = float(prediction_result["churn_probability"])
            risk_level = prediction_result["risk_level"]

            # 🔥 FREEZE DECISION (VERY IMPORTANT)
            is_high_risk = churn_prob >= CHURN_THRESHOLD
            #debug
            print("CHURN PROB:", churn_prob)
            print("THRESHOLD:", CHURN_THRESHOLD)
            print("HIGH RISK?:", is_high_risk)

            # ---------------------------
            # LOW RISK FLOW
            # ---------------------------
            if not is_high_risk:
                print("LOW RISK FLOW → NO GEMINI")
                return {
                    "customer_id": customer_id,
                    "churn_probability": churn_prob,
                    "risk_level": risk_level,
                    "status": "healthy",
                    "action": "none"
                }

            # ---------------------------
            # HIGH RISK FLOW
            # ---------------------------
            print("HIGH RISK FLOW → CALLING GEMINI")

            context = self._build_context(customer_df)

            email = await self.generation_service.generate_email(
                customer_id,
                context
            )


            return {
                "customer_id": customer_id,
                "churn_probability": churn_prob,
                "risk_level": risk_level,
                "status": "at_risk",
                "action": "generate_retention_email",
                "email": email
            }
        except Exception as e:
            print("[RETENTION SERVICE ERROR]", str(e))
            traceback.print_exc()

            return {
                "customer_id": customer_id,
                "status": "error",
                "message": str(e)
            }

    # ---------------------------
    # CONTEXT BUILDER (LLM INPUT SAFETY LAYER)
    # ---------------------------
    def _build_context(self, customer_df):
        """
        Extract ONLY safe, structured features for LLM.
        Prevents hallucination + enforces grounding.
        """

        row = customer_df.iloc[0]

        context = {
            "gender": str(row.get("gender")),
            "senior_citizen": int(row.get("SeniorCitizen")),
            "partner": str(row.get("Partner")),
            "dependents": str(row.get("Dependents")),
            "tenure": int(row.get("tenure")),
            "phone_service": str(row.get("PhoneService")),
            "multiple_lines": str(row.get("MultipleLines")),
            "internet_service": str(row.get("InternetService")),
            "online_security": str(row.get("OnlineSecurity")),
            "online_backup": str(row.get("OnlineBackup")),
            "device_protection": str(row.get("DeviceProtection")),
            "tech_support": str(row.get("TechSupport")),
            "streaming_tv": str(row.get("StreamingTV")),
            "streaming_movies": str(row.get("StreamingMovies")),
            "contract": str(row.get("Contract")),
            "paperless_billing": str(row.get("PaperlessBilling")),
            "payment_method": str(row.get("PaymentMethod")),
            "monthly_charges": float(row.get("MonthlyCharges")),
            "total_charges": float(row.get("TotalCharges")) if str(row.get("TotalCharges")).replace('.', '', 1).isdigit() else 0.0
        }

        return context
