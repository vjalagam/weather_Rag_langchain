# Weather RAG LangGraph Agent

A sophisticated weather automation system built with **LangGraph**, featuring multi-city tracking, RAG-based configurations, and tiered observability.

## 🚀 Complete Workflow
The bot operates in a continuous hourly loop with the following steps:
1.  **Config Sync**: Reads the target cities from a **Google Sheet** (cloud) and merges them with local preferences in `rag_store.json`.
2.  **Graph Activation**: For each city, it invokes a **LangGraph** state machine.
3.  **Tool Reasoning**: The `agent` node uses the LLM to decide if it needs current weather data.
4.  **Weather Fetch**: If needed, the `tools` node calls the **OpenWeather API** (now including humidity).
5.  **Synthesis**: The `model` node processes the raw data into a human-friendly, header-less report.
6.  **Delivery**: Sends the final report and temperature alerts to **Telegram**.
7.  **Telemetry**: Every step is tracked simultaneously via **LangSmith** and **OpenTelemetry**.

---

## 🛠 Why These Tools?

### 1. LangGraph (Orchestration)
- **Why**: Standard LLM chains are linear. LangGraph allows for **cycles and state management**. 
- **Benefit**: It enables the "agent" to decide to call a tool, see the result, and then decide what to do next in a robust, repeatable way.

### 2. DeepSeek (LLM)
- **Why**: High performance at a fraction of the cost of GPT-4.
- **Benefit**: Excellent at following tool-calling schemas and generating clean, formatted summaries.

### 3. LangSmith (Debugging & Cloud Tracing)
- **Why**: Visualizing what happened *inside* an agent's brain is hard.
- **Benefit**: Provides a cloud dashboard where you can see the exact prompt sent to the LLM and the exact JSON returned.

### 4. OpenTelemetry & Jaeger (Local Observability)
- **Why**: Standardized, vendor-neutral tracing.
- **Benefit**: Allows you to see traces locally on your own machine (via Jaeger) without relying on any external cloud service.

### 5. Google Sheets (Remote Config)
- **Why**: Allows you to update the bot's track list without touching code.
- **Benefit**: You can add/remove cities from your phone by just editing a spreadsheet.

### 6. JSON RAG Store (Local Context & Normalization)
- **Why**: LLMs can sometimes get city names slightly wrong, and the OpenWeather API requires precise strings.
- **Benefit**: 
  - **Normalization**: Maps user-friendly names (e.g., "Marvin") to precise API queries (e.g., "Marvin, NC, US").
  - **Dynamic Config**: Stores your preferred units (F vs C), alert thresholds (e.g., "Notify me if below 40°F"), and update intervals.
  - **Single Source of Truth**: Allows the bot to maintain a consistent "memory" of your preferences without hard-coding them.

---

## 📦 Setup & Installation
1.  **Clone**: `git clone https://github.com/vjalagam/weather_Rag_langchain.git`
2.  **Dependencies**: `pip install -r requirements.txt`
3.  **Environment**: Create a `.env` file (see `.env.example`):
    - `OPENWEATHER_API_KEY`, `DEEPSEEK_API_KEY`, `TELEGRAM_BOT_TOKEN`, `LANGCHAIN_API_KEY`.
4.  **Google Auth**: Place your `credentials.json` in the root. The first run will generate `token.json` via a browser login.
5.  **Run**: `python langgraph_weather_agent.py`

## 📊 Observability Dashboards
- **Cloud**: [smith.langchain.com](https://smith.langchain.com)
- **Local**: [http://localhost:16686](http://localhost:16686) (Requires Docker + Jaeger)
