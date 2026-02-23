# Weather RAG LangGraph Agent

A state-of-the-art weather bot built with **LangGraph**, featuring multi-city tracking, RAG-based configurations, and deep observability.

## Features
- **LangGraph Orchestration**: Uses a state-machine architecture for reliable tool calling and summary generation.
- **Hourly Automation**: Automatically fetches weather data for multiple cities on a configurable schedule.
- **Observability**:
  - **LangSmith**: Integrated for cloud-based tracing and debugging.
  - **OpenTelemetry / Jaeger**: Support for standardized local tracing.
- **Dynamic Config**: Loads locations and alert thresholds from `rag_store.json` dynamically.
- **Multi-City Support**: Tracks weather for Charlotte, Marvin, Mooresville, and Atlanta by default.

## Setup
1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt` (Note: ensure you have `langgraph`, `langchain-openai`, `opentelemetry-api`, etc.)
3. Configure your `.env` file with API keys for DeepSeek, OpenWeather, and LangSmith.
4. Run the bot: `python langgraph_weather_agent.py`

## Architecture
The agent uses a graph with the following nodes:
- `agent`: Determines if a weather tool call is needed.
- `tools`: Executes the `get_weather` tool.
- `model`: Processes weather data into a final report.
# weather_Rag_langchain
