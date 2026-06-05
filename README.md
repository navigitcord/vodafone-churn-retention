# Vodafone AI Retention Engine (ML + GenAI System)

## 📌 Overview

The Vodafone Retention Engine is an end-to-end AI system that combines Machine Learning and Generative AI to proactively reduce customer churn.

It predicts customer churn probability using a trained ML model and triggers a GenAI-powered retention workflow to generate personalized, brand-compliant retention emails for high-risk customers.

This system bridges the gap between predictive analytics and automated business actioning.

---

## 🧠 Problem Statement

Telecom customers exhibit high churn rates, leading to revenue loss. While churn prediction models exist, there is a lack of automated decisioning and personalized engagement.

This system solves:

- Who is likely to churn?
- What action should be taken?
- How do we communicate with the customer automatically?

---

## 🏗️ System Architecture

The system is designed in 3 layers:

### 1. Data Layer
- Customer dataset stored in CSV (simulated database)
- Feature alignment with trained ML pipeline

### 2. ML Layer
- Pretrained scikit-learn pipeline (Logistic Regression / ensemble models)
- Outputs churn probability score

### 3. AI Orchestration Layer
- RetentionService → business decision engine
- GenerationService → LLM-based email generation (Gemini)
- Guardrails → output validation & safety checks

---

## 🔁 End-to-End Flow

---

## 🌐 API Endpoint

### GET `/retention/{customer_id}`

### Response:
- churn_probability
- risk_level (low / high)
- status (healthy / at_risk)
- action (none / generate_retention_email)
- email (if applicable)

---

## ⚙️ Tech Stack

- FastAPI (API layer)
- Scikit-learn (ML pipeline)
- Pandas (data processing)
- Google Gemini 2.5 Flash (LLM)
- Async Python (LLM orchestration)
- Joblib (model serialization)

---

## 🚀 How to Run

```bash
uvicorn app.main:app --reload

[Swagger UI - Interactive API Docs](http://127.0.0.1:8000/docs)

---

## Architecture Diagram


                        ┌────────────────────────────┐
                        │        Client / API        │
                        │  GET /retention/{id}       │
                        └────────────┬───────────────┘
                                     │
                                     ▼
                        ┌────────────────────────────┐
                        │        FastAPI Layer       │
                        │   (main.py / routes.py)    │
                        └────────────┬───────────────┘
                                     │
                                     ▼
                    ┌──────────────────────────────────┐
                    │     Customer Repository Layer     │
                    │   (CSV / simulated database)      │
                    └────────────┬─────────────────────┘
                                     │
                                     ▼
                    ┌──────────────────────────────────┐
                    │     Prediction Service (ML)       │
                    │  sklearn pipeline (churn_model)   │
                    │  → churn probability score        │
                    └────────────┬─────────────────────┘
                                     │
                                     ▼
                    ┌──────────────────────────────────┐
                    │     Retention Service (Brain)     │
                    │  Business Decision Engine         │
                    │  - Threshold routing              │
                    │  - Risk classification            │
                    └────────────┬─────────────────────┘
                                     │
                 ┌───────────────────┴───────────────────┐
                 │                                       │
                 ▼                                       ▼
     ┌──────────────────────────┐        ┌──────────────────────────┐
     │   Low Risk Flow          │        │   High Risk Flow         │
     │   (score < threshold)    │        │   (score ≥ threshold)    │
     └────────────┬─────────────┘        └────────────┬─────────────┘
                  │                                   │
                  ▼                                   ▼
     ┌──────────────────────────┐        ┌──────────────────────────┐
     │ Return Status: Healthy   │        │ Generation Service       │
     │ No LLM call              │        │ (Google Gemini LLM)      │
     └──────────────────────────┘        └────────────┬─────────────┘
                                                     │
                                                     ▼
                                      ┌────────────────────────────┐
                                      │ Prompt Builder             │
                                      │ + Vodafone Tone Guidelines │
                                      └────────────┬───────────────┘
                                                     │
                                                     ▼
                                      ┌────────────────────────────┐
                                      │ Guardrails Layer           │
                                      │ - schema validation        │
                                      │ - brand compliance check   │
                                      └────────────┬───────────────┘
                                                     │
                                                     ▼
                                      ┌────────────────────────────┐
                                      │ Final Response             │
                                      │ JSON + Optional Email      │
                                      └────────────────────────────┘
