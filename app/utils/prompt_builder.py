from typing import Dict, List, Any


class PromptBuilder:
    """
    Builds structured prompts for Vodafone Retention Email Generation.
    Designed for production-grade LLM orchestration.
    """

    def __init__(self):
        self.system_prompt = self._get_system_prompt()
        self.brand_guidelines = self._get_brand_guidelines()

    # -----------------------------
    # SYSTEM PROMPT
    # -----------------------------
    def _get_system_prompt(self) -> str:
        return """
                You are Vodafone’s AI Customer Retention Assistant.

                Your job is to generate personalized retention emails for telecom customers.

                You MUST follow Vodafone brand guidelines strictly.
                You MUST NOT hallucinate offers, discounts, or services.
                You MUST only use the provided customer data.
                You MUST return ONLY valid JSON output.
                """

    # -----------------------------
    # BRAND GUIDELINES
    # -----------------------------
    def _get_brand_guidelines(self) -> str:
        return """
Vodafone Tone of Voice Guidelines:

1. Tone:
- Friendly, approachable, warm
- Clear and simple language
- Professional and trustworthy
- Positive and reassuring

2. Writing Style:
- Avoid jargon
- Use short sentences
- Prefer bullet points
- Be concise and human-like

3. Email Structure:
- Subject: engaging and personalized
- Greeting: warm and customer-specific
- Intro: appreciation + context
- Body: bullet points (ONLY from provided data)
- CTA: simple and clear
- Closing: warm and respectful

4. Safety Rules:
- DO NOT invent offers or discounts
- DO NOT assume unprovided services
- DO NOT hallucinate product plans or pricing
"""

    # -----------------------------
    # PUBLIC METHOD
    # -----------------------------
    def build_email_prompt(self, customer_context: Dict[str, Any]) -> str:
        """
        Creates final prompt for LLM generation.
        """

        return f"""
SYSTEM:
{self.system_prompt}

---

BRAND GUIDELINES:
{self.brand_guidelines}

---

CUSTOMER CONTEXT:
{self._format_customer_context(customer_context)}

---

TASK:
Generate a personalized retention email based on the customer data above.

---

STRICT RULES:
- Use ONLY provided customer data
- No invented offers or benefits
- Must follow Vodafone tone of voice
- Must be empathetic and friendly
- Must be concise and structured

---

OUTPUT FORMAT:
You MUST return ONLY valid JSON.

Do NOT include:
- markdown
- backticks
- explanations
- extra text

JSON schema:
{{
  "subject": "string",
  "body": "string"
}}
"""

    # -----------------------------
    # CONTEXT FORMATTER
    # -----------------------------
    def _format_customer_context(self, context: Dict[str, Any]) -> str:
        """
        Safely formats customer data for LLM input.
        Prevents injection / malformed prompts.
        """

        safe_fields = {
            "customer_id": context.get("customer_id"),
            "tenure": context.get("tenure"),
            "contract": context.get("Contract"),
            "services": self._extract_services(context),
            "monthly_charges": context.get("MonthlyCharges"),
            "total_charges": context.get("TotalCharges"),
            "churn_probability": context.get("churn_probability"),
        }

        return str(safe_fields)

    # -----------------------------
    # SERVICE EXTRACTION
    # -----------------------------
    def _extract_services(self, context: Dict[str, Any]) -> List[str]:
        """
        Extract active services for personalization.
        """

        service_keys = [
            "PhoneService",
            "InternetService",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
        ]

        services = []

        for key in service_keys:
            value = context.get(key)
            if value and value not in ["No", "No internet service", "No phone service"]:
                services.append(key)

        return services