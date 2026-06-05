import asyncio
from app.data.customer_repository import CustomerRepository
from app.services.prediction_service import PredictionService
from app.services.retention_service import RetentionService
from app.core.config import DATA_PATH

# # init layers
# repo = CustomerRepository(DATA_PATH)
# pred_service = PredictionService()
# service = RetentionService()

# # sample customer
# sample_id = repo._df.index[0]
# customer_df = repo.get_customer_df(sample_id)

# pred_result = pred_service.predict(customer_df)

# print("Customer ID:", sample_id)
# # print("Prediction Result:", pred_result)

# result = service.evaluate_customer(sample_id, customer_df)
# print("FINAL OUTPUT:\n", result)

# What you have achieved in Step 1

# ✔ Dataset loaded
# ✔ Feature/target separation confirmed
# ✔ Model loaded successfully
# ✔ Pipeline inference works
# ✔ Input schema verified

# What you achieved in Step 2

# ✔ Clean data abstraction layer
# ✔ Fast lookup using index
# ✔ Model-compatible DataFrame output
# ✔ Separation of API from raw CSV

# STEP 3 — Prediction Service (ML Orchestration Layer)

async def run_test():
    repo = CustomerRepository(DATA_PATH)
    service = RetentionService()

    # sample_id = repo._df.index[0]
    # customer_df = repo.get_customer_df(sample_id)

    # result = await service.evaluate_customer(sample_id, customer_df)

    # print("\nFINAL OUTPUT:\n", result)

    #------------------------------------------------------------
    df = repo._df
    test_ids = df.index[:3].tolist()

    results = []

    for cid in test_ids:
        customer_df = repo.get_customer_df(cid)

        result = await service.evaluate_customer(cid, customer_df)

        print("\n==============================")
        print("CUSTOMER:", cid)
        print("RESULT:", result)

        results.append(result)

    return results
    
if __name__ == "__main__":
    asyncio.run(run_test())