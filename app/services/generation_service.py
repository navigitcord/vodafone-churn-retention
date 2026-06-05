import os
import json
import httpx
from dotenv import load_dotenv

load_dotenv()


class GenerationService:
    """
    Responsible for generating Vodafone-compliant retention emails using Gemini.
    Includes:
    - Prompt engineering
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

    # ---------------------------
    # PUBLIC METHOD
    # ---------------------------
    async def generate_email(self, customer_id: str, context: dict):
        """
        Main entry point for email generation
        """

        prompt = self._build_prompt(customer_id, context)

        try:
            response_text = await self._call_llm(prompt)

            # print(response_text) # debug

            parsed = self._parse_response(response_text)

            validated = self._validate(parsed)

            if validated:
                return validated

            return self._fallback_email(context)

        except Exception as e:
            print(f"[GEN ERROR] {str(e)}")
            return self._fallback_email(context)

    # ---------------------------
    # PROMPT BUILDER
    # ---------------------------
    def _build_prompt(self, customer_id: str, context: dict):
        """
        Strict prompt with Vodafone tone + structured output requirement
        """

        return f"""
You are a customer retention assistant for Vodafone.

Your task is to generate a personalized retention email.

STRICT RULES:
- Follow Vodafone tone: friendly, clear, professional, reassuring
- Do NOT invent discounts or offers
- Use ONLY the customer data provided
- Do NOT add extra commentary
- Output MUST be valid JSON only

EMAIL STRUCTURE REQUIRED:
{{
  "subject": "...",
  "body": "..."
}}

CUSTOMER DATA:
Customer ID: {customer_id}
Tenure: {context.get("tenure")}
Contract: {context.get("contract")}
Monthly Charges: {context.get("monthly_charges")}
Internet Service: {context.get("internet_service")}
Tech Support: {context.get("tech_support")}
Streaming TV: {context.get("streaming_tv")}
Streaming Movies: {context.get("streaming_movies")}
Payment Method: {context.get("payment_method")}

BRAND GUIDELINES (IMPORTANT):
- Friendly and approachable tone
- Short sentences
- Bullet points in body
- Positive and reassuring language
- No aggressive sales language

EMAIL REQUIREMENTS:
1. Subject should be engaging but simple
2. Body must include:
   - Greeting
   - Appreciation message
   - 2–3 bullet benefits based on usage
   - Gentle CTA
   - Warm closing

Return ONLY JSON.
""".strip()

    # ---------------------------
    # GEMINI API CALL (ASYNC)
    # ---------------------------
    async def _call_llm(self, prompt: str):
        """
        Async call to Gemini Flash
        """
        print("CALLING GEMINI...")

        headers = {
            "Content-Type": "application/json"
        }

        payload = {
            "contents": [
                {
                    "parts": [{"text": prompt}]
                }
            ]
        }

        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.post(
                self.endpoint,
                headers=headers,
                json=payload
            )

        if response.status_code != 200:
            raise Exception(f"LLM API failed: {response.text}")

        data = response.json()

        return data["candidates"][0]["content"]["parts"][0]["text"]

    # ---------------------------
    # RESPONSE PARSER
    # ---------------------------
    def _parse_response(self, response_text: str):
        """
        Extract JSON safely from LLM response
        """

        try:
            # clean response (in case model adds text)
            start = response_text.find("{")
            end = response_text.rfind("}") + 1

            json_str = response_text[start:end]

            return json.loads(json_str)

        except Exception:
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

        forbidden_words = [ "guarantee", "free money", "discount", "cashback" ]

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
        Safe deterministic email if LLM fails
        """

        return {
            "subject": "We value your connection with Vodafone",
            "body": f"""
Hi,

We truly appreciate your continued trust in Vodafone.

Based on your usage, we want to ensure you're getting the best experience:
- Reliable connectivity tailored to your needs
- Dedicated support whenever you need help
- Flexible plans designed for you

If you’d like to explore better options, we’re here to help.

Thank you for being with us.

Best regards,  
Vodafone Customer Care Team
""".strip(),
            "fallback": True
        }