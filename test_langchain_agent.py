import os
import gspread
import requests
import asyncio
import json
from datetime import datetime
from dotenv import load_dotenv
from telegram import Bot
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate

# Load environment variables
load_dotenv()

# Configuration - Load from environment variables
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
RAG_STORE_PATH = os.getenv("RAG_STORE_PATH", "rag_store.json")

# Google Sheets API setup
SCOPES = ['https://www.googleapis.com/auth/spreadsheets.readonly']
SHEET_ID = os.getenv("GOOGLE_SHEET_ID", "1MGjfcoNzNPUJILc-ozq9ikknKUwi1nPW12X0hL_jkco")
RANGE_NAME = "Sheet1!A:A"
GOOGLE_ACCOUNT = os.getenv("GOOGLE_ACCOUNT", "ailearnyou@gmail.com")

# Validate required credentials
def validate_credentials():
    """Check if all required credentials are set"""
    required = ["TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "OPENWEATHER_API_KEY", "DEEPSEEK_API_KEY"]
    missing = [cred for cred in required if not os.getenv(cred)]
    if missing:
        raise ValueError(f"Missing required credentials in .env file: {', '.join(missing)}")

telegram_bot = None

def load_rag_store():
    try:
        with open(RAG_STORE_PATH, "r") as f:
            return json.load(f)
    except Exception as e:
        print(f"Warning: could not load RAG store from {RAG_STORE_PATH}: {e}")
        return {}

def normalize_city(raw_city: str, rag_store: dict):
    city = (raw_city or "").strip()
    key = city.lower()
    aliases = rag_store.get("city_normalization", {}).get("aliases", {})
    if key in aliases:
        item = aliases[key] or {}
        query = item.get("query", city)
        display_name = item.get("display_name", city)
        return query, display_name
    return city, city

def get_user_preferences(rag_store: dict):
    prefs = rag_store.get("user_preferences", {})
    units = str(prefs.get("units", "C")).upper()
    if units not in {"C", "F"}:
        units = "C"
    return {
        "units": units,
        "temp_alert_below": prefs.get("temp_alert_below"),
        "temp_alert_above": prefs.get("temp_alert_above"),
        "wind_alert_mph": prefs.get("wind_alert_mph"),
        "include_humidity": bool(prefs.get("include_humidity", False)),
    }

def get_city_from_sheet():
    """Fetch city names from Google Sheet"""
    try:
        creds = None
        if os.path.exists('token.json'):
            creds = Credentials.from_authorized_user_file('token.json', SCOPES)
        
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                flow = InstalledAppFlow.from_client_secrets_file('credentials.json', SCOPES)
                creds = flow.run_local_server(port=0)
            with open('token.json', 'w') as token:
                token.write(creds.to_json())
        
        gc = gspread.authorize(creds)
        sheet = gc.open_by_key(SHEET_ID)
        values = sheet.sheet1.get_all_values()
        cities = [row[0] for row in values if row]
        return cities
    except Exception as e:
        print(f"Error reading from Google Sheet: {e}")
        return ["Charlotte"]

async def send_telegram_message(message):
    """Send message to Telegram"""
    try:
        # Always print the full message to the terminal for local visibility
        print(f"[TERMINAL] {message}")

        if not telegram_bot:
            print("[TERMINAL] telegram_bot not initialized; skipping Telegram send.")
            return

        msg = await telegram_bot.send_message(chat_id=TELEGRAM_CHAT_ID, text=message)
        print(f"Telegram message sent: {str(msg)[:200]}")
    except Exception as e:
        print(f"Error sending Telegram message: {e}")
        raise

# Define your tool with real weather data
@tool
def get_weather(city: str) -> str:
    """Get current weather for a given city."""
    try:
        if not OPENWEATHER_API_KEY:
            return f"Could not get weather for {city}: OPENWEATHER_API_KEY is not set"

        key_suffix = OPENWEATHER_API_KEY[-4:] if len(OPENWEATHER_API_KEY) >= 4 else "****"
        url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={OPENWEATHER_API_KEY}&units=metric"
        response = requests.get(url, timeout=15)
        if response.status_code == 200:
            data = response.json()
            temp = data['main']['temp']
            description = data['weather'][0]['description']
            return f"Weather in {city}: {temp}°C, {description}"
        else:
            try:
                err = response.json().get('message', '')
            except Exception:
                err = ''
            if err:
                return f"Could not get weather for {city} (HTTP {response.status_code}, key=***{key_suffix}): {err}"
            return f"Could not get weather for {city} (HTTP {response.status_code}, key=***{key_suffix})"
    except Exception as e:
        return f"Error getting weather for {city}: {str(e)}"

# Initialize the DeepSeek model
if not DEEPSEEK_API_KEY:
    raise ValueError("DEEPSEEK_API_KEY is not set")

llm = ChatOpenAI(
    model="deepseek-chat",
    api_key=DEEPSEEK_API_KEY,
    base_url="https://api.deepseek.com/v1"
)

# Create a prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful weather assistant. Provide brief weather insights."),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

# Create the agent
agent = create_tool_calling_agent(llm, [get_weather], prompt)

# Create an agent executor
agent_executor = AgentExecutor(agent=agent, tools=[get_weather], verbose=False)

# Weather update function
async def hourly_weather_update():
    """Send weather update for cities from Google Sheet"""
    try:
        rag_store = load_rag_store()
        prefs = get_user_preferences(rag_store)
        units = prefs["units"]

        cities = get_city_from_sheet()
        weather_updates = []
        alerts = []
        
        for city in cities:
            query_city, display_city = normalize_city(city, rag_store)

            url = f"https://api.openweathermap.org/data/2.5/weather?q={query_city}&appid={OPENWEATHER_API_KEY}&units=metric"
            response = requests.get(url, timeout=15)
            if response.status_code != 200:
                try:
                    err = response.json().get("message", "")
                except Exception:
                    err = ""
                suffix = OPENWEATHER_API_KEY[-4:] if OPENWEATHER_API_KEY and len(OPENWEATHER_API_KEY) >= 4 else "****"
                if err:
                    weather_updates.append(f"Could not get weather for {display_city} (HTTP {response.status_code}, key=***{suffix}): {err}")
                else:
                    weather_updates.append(f"Could not get weather for {display_city} (HTTP {response.status_code}, key=***{suffix})")
                continue

            data = response.json()
            c = float(data["main"]["temp"])
            humidity = data["main"].get("humidity")
            wind_mps = float(data.get("wind", {}).get("speed", 0.0))

            if units == "F":
                temp = c * 9.0 / 5.0 + 32.0
                temp_str = f"{temp:.1f}°F"
            else:
                temp = c
                temp_str = f"{temp:.1f}°C"

            description = (data.get("weather") or [{}])[0].get("description", "")
            line = f"Weather in {display_city}: {temp_str}, {description}".strip().rstrip(",")

            if prefs["include_humidity"] and humidity is not None:
                line += f", humidity {humidity}%"

            weather_updates.append(line)

            low = prefs["temp_alert_below"]
            high = prefs["temp_alert_above"]
            if low is not None and temp < float(low):
                alerts.append(f"{display_city}: temperature below {low}{'°F' if units == 'F' else '°C'}")
            if high is not None and temp > float(high):
                alerts.append(f"{display_city}: temperature above {high}{'°F' if units == 'F' else '°C'}")

            wind_alert = prefs["wind_alert_mph"]
            wind_mph = wind_mps * 2.23694
            if wind_alert is not None and wind_mph > float(wind_alert):
                alerts.append(f"{display_city}: high wind {wind_mph:.0f} mph")
        
        if weather_updates:
            message = "🌤️ Weather Update:\n" + "\n".join(weather_updates)
            if alerts:
                message += "\n\n⚠️ Alerts:\n" + "\n".join(alerts)
            await send_telegram_message(message)
        else:
            await send_telegram_message("No weather data available")
    except Exception as e:
        await send_telegram_message(f"Error getting weather update: {str(e)}")

# Start scheduler
async def start_scheduler():
    """Initialize bot, send a single test message and one weather update, then exit."""
    global telegram_bot
    telegram_bot = Bot(token=TELEGRAM_BOT_TOKEN)

    print("Sending one-time startup message and initial weather update...")

    # Validate bot token by fetching bot info
    try:
        info = await telegram_bot.get_me()
        print(f"Bot info: {info}")
    except Exception as e:
        print(f"Warning: could not verify bot token with get_me(): {e}")

    # Send test message to confirm bot is working
    try:
        await send_telegram_message("🤖 Weather bot started successfully! Sending one-time update now.")
    except Exception as e:
        print(f"Warning: Could not send test message: {e}")

    # Send initial weather update once
    await hourly_weather_update()
    print("One-time update sent. Exiting.")

if __name__ == "__main__":
    print("Starting weather bot with Telegram notifications...")
    
    try:
        validate_credentials()
    except ValueError as e:
        print(f"❌ Error: {e}")
        print("\nSetup Instructions:")
        print("1. Copy .env.example to .env")
        print("2. Edit .env and add your credentials:")
        print("   - TELEGRAM_BOT_TOKEN: Get from @BotFather on Telegram")
        print("   - TELEGRAM_CHAT_ID: Your Telegram Chat ID")
        print("   - OPENWEATHER_API_KEY: Get from openweathermap.org")
        print("   - DEEPSEEK_API_KEY: Get from DeepSeek API")
        exit(1)
    
    print("✅ All credentials loaded successfully")
    asyncio.run(start_scheduler())
