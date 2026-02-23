import os                # OS interface (env vars, file paths)
import gspread           # Google Sheets API client
import requests          # HTTP library for calling OpenWeather API
import asyncio           # Asynchronous I/O for Telegram and scheduling
import json              # JSON parsing/saving for rag_store.json
from datetime import datetime             # Date/time formatting for reports
from collections import defaultdict      # For grouping forecast data by day
from typing import Annotated, TypedDict, List, Union # Static type hinting for LangGraph state
from dotenv import load_dotenv           # Load credentials from .env file
from telegram import Bot                 # Telegram Bot API wrapper
from google.auth.transport.requests import Request    # Helper for refreshing Google tokens
from google.oauth2.credentials import Credentials  # Google OAuth token management
from google_auth_oauthlib.flow import InstalledAppFlow # Local UI for Google auth flow

from langchain_openai import ChatOpenAI  # OpenAI-compatible LLM client (DeepSeek)
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage # Message types for Agent state
from langchain_core.prompts import ChatPromptTemplate # Prompt structure
from langchain_core.tools import tool    # LangChain tool decorator
from langgraph.graph import StateGraph, END # Core LangGraph orchestration classes
from langgraph.prebuilt import ToolNode  # Pre-built node for executing LangChain tools
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.langchain import LangchainInstrumentor

# Load environment variables
load_dotenv()

# Basic configuration
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
RAG_STORE_PATH = os.getenv("RAG_STORE_PATH", "rag_store.json")
SHEET_ID = os.getenv("GOOGLE_SHEET_ID", "1MGjfcoNzNPUJILc-ozq9ikknKUwi1nPW12X0hL_jkco")
SCOPES = ['https://www.googleapis.com/auth/spreadsheets.readonly']

# ---------------------------------------------------------
# 1. State Definition
# ---------------------------------------------------------

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], lambda x, y: x + y]

# ---------------------------------------------------------
# 2. Tools
# ---------------------------------------------------------

@tool
def get_weather(city: str) -> str:
    """Get current weather for a given city."""
    try:
        url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={OPENWEATHER_API_KEY}&units=metric"
        response = requests.get(url, timeout=15)
        if response.status_code == 200:
            data = response.json()
            temp = data['main']['temp']
            description = data['weather'][0]['description']
            humidity = data['main'].get('humidity')
            report = f"Weather in {city}: {temp}°C, {description}"
            if humidity is not None:
                report += f", humidity {humidity}%"
            return report
        return f"Could not get weather for {city} (HTTP {response.status_code})"
    except Exception as e:
        return f"Error: {str(e)}"

tools = [get_weather]
tool_node = ToolNode(tools)

# ---------------------------------------------------------
# 3. Model Setup & Graph Nodes
# ---------------------------------------------------------

llm = ChatOpenAI(
    model="deepseek-chat",
    api_key=DEEPSEEK_API_KEY,
    base_url="https://api.deepseek.com/v1"
).bind_tools(tools)

def call_model(state: AgentState):
    messages = state['messages']
    response = llm.invoke(messages)
    return {"messages": [response]}

def should_continue(state: AgentState):
    last_message = state['messages'][-1]
    if last_message.tool_calls:
        return "tools"
    return END

# ---------------------------------------------------------
# 4. Graph Construction
# ---------------------------------------------------------

workflow = StateGraph(AgentState)
workflow.add_node("agent", call_model)
workflow.add_node("tools", tool_node)

workflow.set_entry_point("agent")
workflow.add_conditional_edges("agent", should_continue)
workflow.add_edge("tools", "agent")

app = workflow.compile()

app = workflow.compile()

# ---------------------------------------------------------
# 5. OpenTelemetry Integration
# ---------------------------------------------------------

def init_otel():
    # Initialize OpenTelemetry
    exporter_type = os.getenv("OTEL_EXPORTER_TYPE", "console").lower()
    
    provider = TracerProvider()
    if exporter_type == "otlp":
        processor = BatchSpanProcessor(OTLPSpanExporter())
        print("📡 OpenTelemetry OTLP exporter initialized.")
    else:
        processor = BatchSpanProcessor(ConsoleSpanExporter())
        print("🖥️ OpenTelemetry Console exporter initialized.")
        
    provider.add_span_processor(processor)
    trace.set_tracer_provider(provider)
    
    # Instrument LangChain
    LangchainInstrumentor().instrument()
    print("✅ OpenTelemetry instrumentation initialized.")

# ---------------------------------------------------------
# 6. Helper Functions (Ported from test_langchain_agent.py)
# ---------------------------------------------------------

def validate_credentials():
    required = ["TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "OPENWEATHER_API_KEY", "DEEPSEEK_API_KEY"]
    missing = [cred for cred in required if not os.getenv(cred)]
    if missing:
        raise ValueError(f"Missing required credentials: {', '.join(missing)}")

def load_rag_store():
    try:
        with open(RAG_STORE_PATH, "r") as f:
            return json.load(f)
    except Exception:
        return {}

def normalize_city(raw_city: str, rag_store: dict):
    city = (raw_city or "").strip()
    key = city.lower()
    aliases = rag_store.get("city_normalization", {}).get("aliases", {})
    if key in aliases:
        item = aliases[key] or {}
        return item.get("query", city), item.get("display_name", city)
    return city, city

def get_user_preferences(rag_store: dict):
    prefs = rag_store.get("user_preferences", {})
    units = str(prefs.get("units", "C")).upper()
    return {
        "units": units if units in {"C", "F"} else "C",
        "temp_alert_below": prefs.get("temp_alert_below"),
        "temp_alert_above": prefs.get("temp_alert_above"),
        "wind_alert_mph": prefs.get("wind_alert_mph"),
        "include_humidity": bool(prefs.get("include_humidity", False)),
    }

def get_forecast_settings(rag_store: dict):
    settings = rag_store.get("forecast", {})
    return {
        "enabled": bool(settings.get("enabled", False)),
        "cities": {str(c).strip().lower() for c in settings.get("cities", [])},
        "days": min(max(int(settings.get("days", 2)), 1), 5)
    }

def get_scheduling_settings(rag_store: dict):
    settings = rag_store.get("scheduling", {})
    interval = float(settings.get("interval_hours", 1))
    return {"interval_hours": max(interval, 0.0002)}

def summarize_5day_forecast(forecast_json: dict, units: str, days: int):
    buckets = defaultdict(lambda: {"temps": [], "descs": defaultdict(int)})
    for item in forecast_json.get("list", []):
        dt_txt = item.get("dt_txt")
        if not dt_txt: continue
        try:
            day_key = datetime.strptime(dt_txt, "%Y-%m-%d %H:%M:%S").strftime("%Y-%m-%d")
            buckets[day_key]["temps"].append(float(item["main"]["temp"]))
            weather = (item.get("weather") or [{}])[0]
            if weather.get("description"):
                buckets[day_key]["descs"][weather["description"]] += 1
        except Exception: continue

    lines = []
    for day_key in sorted(buckets.keys())[:days]:
        temps = buckets[day_key]["temps"]
        if not temps: continue
        low_c, high_c = min(temps), max(temps)
        if units == "F":
            t = f"{low_c * 1.8 + 32:.0f}–{high_c * 1.8 + 32:.0f}°F"
        else:
            t = f"{low_c:.0f}–{high_c:.0f}°C"
        descs = buckets[day_key]["descs"]
        desc = max(descs.items(), key=lambda kv: kv[1])[0] if descs else ""
        day_display = datetime.strptime(day_key, "%Y-%m-%d").strftime("%a %m/%d")
        lines.append(f"{day_display}: {t}{(', ' + desc) if desc else ''}")
    return lines

def get_city_from_sheet():
    try:
        creds = None
        if os.path.exists('token.json'):
            creds = Credentials.from_authorized_user_file('token.json', SCOPES)
        
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                try:
                    creds.refresh(Request())
                except Exception as refresh_error:
                    print(f"Token refresh failed: {refresh_error}. Re-authenticating...")
                    creds = None # Trigger full auth flow
            
            if not creds:
                flow = InstalledAppFlow.from_client_secrets_file('credentials.json', SCOPES)
                creds = flow.run_local_server(port=0)
            
            with open('token.json', 'w') as token:
                token.write(creds.to_json())
        
        gc = gspread.authorize(creds)
        sheet = gc.open_by_key(SHEET_ID)
        return [row[0] for row in sheet.sheet1.get_all_values() if row]
    except Exception as e:
        print(f"Error reading Sheet: {e}")
        # If grant is invalid, recommend deleting token.json
        if "invalid_grant" in str(e).lower():
            print("⚠️ Authentication revoked or expired. Please delete token.json and run again.")
        return ["Charlotte", "Marvin, NC", "Mooresville", "Atlanta"]

async def send_telegram_message(bot, message):
    try:
        print(f"[TERMINAL] {message}")
        if bot:
            await bot.send_message(chat_id=TELEGRAM_CHAT_ID, text=message)
    except Exception as e:
        print(f"Telegram error: {e}")

# ---------------------------------------------------------
# 6. Core Logic & Scheduler
# ---------------------------------------------------------

async def hourly_weather_update(bot):
    rag_store = load_rag_store()
    prefs = get_user_preferences(rag_store)
    forecast_settings = get_forecast_settings(rag_store)
    units = prefs["units"]

    cities = get_city_from_sheet()
    weather_updates = []
    alerts = []
    forecast_sections = []
    
    for city in cities:
        # Use the LangGraph app to handle the weather check
        # This ensures the process is traced in LangSmith/OpenTelemetry
        query_city, display_city = normalize_city(city, rag_store)
        
        # We invoke the graph with a message. The graph uses the 'get_weather' tool.
        # Note: We pass the fully qualified query_city to the agent.
        input_msg = f"Give me a weather report for {query_city}. Mention temperature and description."
        if prefs["include_humidity"]:
            input_msg += " Include humidity."
        
        try:
            # Running the graph synchronously for this iteration
            # In a real LangGraph app, you might use 'astream' or 'ainvoke'
            result = app.invoke({"messages": [HumanMessage(content=input_msg)]})
            
            # The last message should be the agent's response
            agent_response = result["messages"][-1].content
            weather_updates.append(f"{display_city}: {agent_response}")
            
            # For Alerts and Forecast, we still need the raw data
            # (In a more complex graph, the agent would return structured data)
            url = f"https://api.openweathermap.org/data/2.5/weather?q={query_city}&appid={OPENWEATHER_API_KEY}&units=metric"
            resp = requests.get(url, timeout=15)
            if resp.status_code == 200:
                data = resp.json()
                c = float(data["main"]["temp"])
                wind_mph = float(data.get("wind", {}).get("speed", 0.0)) * 2.23694
                
                low, high = prefs["temp_alert_below"], prefs["temp_alert_above"]
                curr_temp = c * 1.8 + 32 if units == "F" else c
                if low is not None and curr_temp < float(low):
                    alerts.append(f"{display_city}: temperature below {low}{units}")
                if high is not None and curr_temp > float(high):
                    alerts.append(f"{display_city}: temperature above {high}{units}")
                if prefs["wind_alert_mph"] and wind_mph > float(prefs["wind_alert_mph"]):
                    alerts.append(f"{display_city}: high wind {wind_mph:.0f} mph")

                if forecast_settings["enabled"] and city.strip().lower() in forecast_settings["cities"]:
                    f_url = f"https://api.openweathermap.org/data/2.5/forecast?q={query_city}&appid={OPENWEATHER_API_KEY}&units=metric"
                    f_resp = requests.get(f_url, timeout=15)
                    if f_resp.status_code == 200:
                        lines = summarize_5day_forecast(f_resp.json(), units, forecast_settings["days"])
                        if lines:
                            forecast_sections.append(f"{display_city} 5-Day Forecast:\n" + "\n".join(lines))
        except Exception as e:
            weather_updates.append(f"Could not get weather for {display_city}: {str(e)}")

    if weather_updates:
        # Join the updates into a single report
        message = "\n".join(weather_updates)
        if alerts: message += "\n\n⚠️ Alerts:\n" + "\n".join(alerts)
        if forecast_sections: message += "\n\n📅 Forecast:\n" + "\n\n".join(forecast_sections)
        await send_telegram_message(bot, message.strip())

async def run_bot():
    validate_credentials()
    init_otel()
    bot = Bot(token=TELEGRAM_BOT_TOKEN)
    await send_telegram_message(bot, "🤖 LangGraph Weather Bot started!")

    while True:
        await hourly_weather_update(bot)
        rag_store = load_rag_store()
        interval = get_scheduling_settings(rag_store)["interval_hours"]
        print(f"Sleeping for {interval} hours...")
        await asyncio.sleep(interval * 3600)

if __name__ == "__main__":
    asyncio.run(run_bot())
