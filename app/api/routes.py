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


@router.get("/retention/{customer_id}",response_model=RetentionResponse)
async def get_retention_action(customer_id: str):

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

        latency = time.time() - start_time

        result["latency_ms"] = round(latency * 1000, 2)
        return result

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )