from fastapi import APIRouter, HTTPException
from app.data.customer_repository import CustomerRepository
from app.services.retention_service import RetentionService
from app.models.schemas import RetentionResponse
from app.core.config import DATA_PATH
from app.core.logging import logger
import time

router = APIRouter()

# Initialize services once (important for performance)
repo = CustomerRepository(DATA_PATH)
service = RetentionService()


@router.get("/retention/{customer_id}",response_model=RetentionResponse, responses={
        200: {
            "description": "Successful Response",
            "content": {
                "application/json": {
                    "example": {
                        "customer_id": "2824-AHFTR",
                        "churn_probability": 0.78,
                        "risk_level": "high",
                        "status": "at_risk",
                        "action": "generate_retention_email",
                        "email": {
                            "subject": "Thank you for being a Vodafone customer..",
                            "body": "Hi, we value your loyalty..."
                        }
                    }
                }
            }
        }
    }
)
async def get_retention_action(customer_id: str):
    """
    This endpoint predicts customer churn probability and generates a retention strategy.

    Flow:
    - Fetch customer data
    - Run ML churn prediction
    - If churn < threshold → return 'healthy'
    - If churn ≥ threshold → generate personalized retention email using GenAI (Gemini)

    Returns structured JSON response with optional email.
    """

    # ----------------------------
    # STEP 1: FETCH CUSTOMER
    # ----------------------------
    start_time = time.time()
    customer_df = repo.get_customer_df(customer_id)

    print(f"[API REQUEST] customer_id={customer_id}")
    logger.info(f"Request received: {customer_id}")

    if customer_df is None:
        raise HTTPException(
            status_code=404,
            detail=f"Customer {customer_id} not found"
        )

    # ----------------------------
    # STEP 2: RUN ORCHESTRATION
    # ----------------------------
    try:
        result = await service.evaluate_customer(customer_id, customer_df)

        latency_sec = time.time() - start_time

        result["latency_sec"] = round(latency_sec, 2)
        return result

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )