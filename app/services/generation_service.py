import re
import os
import json
import httpx
import asyncio
import random
from dotenv import load_dotenv
from app.utils.prompt_builder import PromptBuilder

load_dotenv()


class GenerationService:
    """
    Responsible for generating Vodafone-compliant retention emails using Gemini.
    Includes:
    - Call PromptBuilder
    - Async LLM call
    - Guardrails validation
    - Safe fallback
    """

    def __init__(self):
        self.api_key = os.getenv("GEMINI_API_KEY")
        self.model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

        self.endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )

        self.prompt_builder = PromptBuilder()

    # ---------------------------
    # PUBLIC METHOD
    # ---------------------------
    async def generate_email(self, customer_id: str, context: dict):
        """
        Main entry point for email generation
        """

        # STEP 1: Build prompt using dedicated module
        prompt = self.prompt_builder.build_email_prompt(context)

        try:
            # STEP 2: Call LLM
            response_text = await self._call_llm(prompt)

            # STEP 3: Parse response
            parsed = self._parse_response(response_text)

            # STEP 4: Validate output
            validated = self._validate(parsed)

            if validated:
                return validated

            return self._fallback_email(context)

        except Exception as e:
            return self._fallback_email(context)

    # ---------------------------
    # GEMINI API CALL (ASYNC)
    # ---------------------------
    async def _call_llm(self, prompt: str, retries: int = 3) -> str:
        """
        Robust Gemini API call with retry + exponential backoff
        """

        payload = {
            "contents": [
                {
                    "parts": [{"text": prompt}]
                }
            ]
        }

        async with httpx.AsyncClient(timeout=30) as client:

            for attempt in range(retries):
                try:
                    response = await client.post(self.endpoint, json=payload)

                    # If success
                    if response.status_code == 200:
                        data = response.json()
                        return data["candidates"][0]["content"]["parts"][0]["text"]

                    # If rate limited or server error → retry
                    if response.status_code in [429, 500, 503]:
                        wait_time = (2 ** attempt) + random.uniform(0, 1)
                        print(f"[LLM RETRY] Attempt {attempt+1}, waiting {wait_time:.2f}s")
                        await asyncio.sleep(wait_time)
                        continue

                    # Other errors → fail fast
                    response.raise_for_status()

                except Exception as e:
                    print(f"[LLM ERROR] Attempt {attempt+1}: {str(e)}")

                    if attempt == retries - 1:
                        raise

                    wait_time = (2 ** attempt)
                    await asyncio.sleep(wait_time)

        raise Exception("LLM failed after retries")

    # ---------------------------
    # RESPONSE PARSER
    # ---------------------------
    def _parse_response(self, response_text: str):
        """
        Robust JSON extraction from LLM output
        """

        if not response_text:
            return None

        try:
            # STEP 1: direct parse
            return json.loads(response_text)

        except json.JSONDecodeError:
            pass

        try:
            # STEP 2: extract JSON block using regex
            match = re.search(r"\{.*\}", response_text, re.DOTALL)
            if match:
                return json.loads(match.group(0))

        except Exception as e:
            print(f"[PARSE ERROR] Regex extraction failed: {str(e)}")

        print("[PARSE ERROR] Completely invalid JSON from LLM")
        return None

    # ---------------------------
    # GUARDRAILS
    # ---------------------------
    def _validate(self, data: dict):
        """
        Ensures output is safe + structured
        """

        if not data:
            return None

        required_keys = {"subject", "body"}

        if not required_keys.issubset(data.keys()):
            return None

        body = data.get("body", "").lower()

        forbidden_words = [ "guarantee", "free money", "cashback" ]

        if any(word in body for word in forbidden_words):
            return None

        if len(body) < 50:
            return None

        return data

    # ---------------------------
    # FALLBACK EMAIL (SAFE OUTPUT)
    # ---------------------------
    def _fallback_email(self, context: dict):
        """
        Safe fallback when LLM fails
        """

        return {
            "subject": "We value your connection with Vodafone",
            "body": (
                "Hi,\n\n"
                "We truly appreciate having you as our customer.\n"
                "We’re continuously working to improve your experience.\n\n"
                "If you need any assistance, our support team is here to help.\n\n"
                "Best regards,\nVodafone Team"
            )
        }