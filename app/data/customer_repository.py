import pandas as pd

class CustomerRepository:
    """
    Responsible for loading and fetching customer data.
    Acts as a lightweight in-memory data store.
    """

    def __init__(self, data_path: str):
        self.data_path = data_path
        self._df = None
        self._load_data()

    # STEP 1.1 — Load dataset + inspect schema
    def _load_data(self):
        """Load CSV into memory once"""
        self._df = pd.read_csv(self.data_path)

        # Ensure customerID exists
        if "customerID" not in self._df.columns:
            raise ValueError("customerID column missing in dataset")

        # Set index for fast lookup
        self._df.set_index("customerID", inplace=True)

        print(f"[DATA] Loaded dataset with shape: {self._df.shape}")

    # def get_customer(self, customer_id: str) -> dict:
    #     """
    #     Returns raw customer record as dict
    #     """
    #     if customer_id not in self._df.index:
    #         return None

    #     return self._df.loc[customer_id].to_dict()
    
    def get_customer_df(self, customer_id: str) -> pd.DataFrame:
        """
        Returns raw customer record as df
        """
        
        if customer_id not in self._df.index:
            return None

        df = self._df.loc[[customer_id]].reset_index()

        # 🔥 CRITICAL FIX: ensure no None/NaN issues
        df = df.fillna("None")

        return df

    def get_customer_df(self, customer_id: str) -> pd.DataFrame:
        """
        Returns customer as DataFrame (required for sklearn pipeline)
        """
        if customer_id not in self._df.index:
            return None

        return self._df.loc[[customer_id]].reset_index()