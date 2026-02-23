import os
import gspread
import requests
import asyncio
import json
from datetime import datetime
from collections import defaultdict
from dotenv import load_dotenv
from telegram import Bot
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate

# Load environment variables from a local .env file (kept out of git)
load_dotenv()

# Basic configuration (loaded from environment variables)
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

# Lightweight local “RAG store” (JSON file) used for:
# - City name normalization (e.g. "marvin, nc" -> "Marvin,US")
# - User preferences (units, alert thresholds)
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
    # Reads rag_store.json (or whatever RAG_STORE_PATH points to).
    # If the file is missing or invalid JSON, we continue with empty defaults.
    try:
        with open(RAG_STORE_PATH, "r") as f:
            return json.load(f)
    except Exception as e:
        print(f"Warning: could not load RAG store from {RAG_STORE_PATH}: {e}")
        return {}

def normalize_city(raw_city: str, rag_store: dict):
    # Converts a city string from the Google Sheet into:
    # - query string for OpenWeather
    # - display name for Telegram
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
    # Pull user settings from rag_store.json. These control message formatting.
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

def get_forecast_settings(rag_store: dict):
    # Forecast settings are optional. When enabled, we call OpenWeather /forecast
    # (5-day max) and summarize it into a few daily lines.
    settings = rag_store.get("forecast", {})
    enabled = bool(settings.get("enabled", False))
    raw_cities = settings.get("cities", [])
    cities = [str(c).strip().lower() for c in raw_cities if str(c).strip()]
    days = settings.get("days", 2)
    try:
        days = int(days)
    except Exception:
        days = 2
    if days < 1:
        days = 1
    if days > 5:
        days = 5
    return {"enabled": enabled, "cities": set(cities), "days": days}

def get_scheduling_settings(rag_store: dict):
    # scheduling settings control the frequency of updates.
    settings = rag_store.get("scheduling", {})
    interval_hours = settings.get("interval_hours", 1)
    try:
        interval_hours = float(interval_hours)
    except Exception:
        interval_hours = 1.0
    
    # Floor at 0.0002 hours (~1 second) for safety, though typically expect 1+
    if interval_hours < 0.0002:
        interval_hours = 0.0002
    return {"interval_hours": interval_hours}

def fetch_5day_forecast(query_city: str):
    # OpenWeather 5-day forecast endpoint (3-hour increments)
    url = f"https://api.openweathermap.org/data/2.5/forecast?q={query_city}&appid={OPENWEATHER_API_KEY}&units=metric"
    return requests.get(url, timeout=15)

def summarize_5day_forecast(forecast_json: dict, units: str, days: int):
    # Groups the 3-hour forecast into per-day min/max and “most common” description.
    """Summarize OpenWeather 5-day/3-hour forecast into per-day min/max and a simple description."""
    buckets = defaultdict(lambda: {"temps": [], "descs": defaultdict(int)})
    items = forecast_json.get("list", [])
    for item in items:
        dt_txt = item.get("dt_txt")
        if not dt_txt:
            continue
        try:
            day_key = datetime.strptime(dt_txt, "%Y-%m-%d %H:%M:%S").strftime("%Y-%m-%d")
        except Exception:
            continue

        main = item.get("main", {})
        if "temp" in main:
            try:
                buckets[day_key]["temps"].append(float(main["temp"]))
            except Exception:
                pass

        weather = (item.get("weather") or [{}])[0]
        desc = weather.get("description")
        if desc:
            buckets[day_key]["descs"][desc] += 1

    lines = []
    for day_key in sorted(buckets.keys()):
        if len(lines) >= days:
            break
        temps = buckets[day_key]["temps"]
        if not temps:
            continue
        low_c = min(temps)
        high_c = max(temps)

        if units == "F":
            low = low_c * 9.0 / 5.0 + 32.0
            high = high_c * 9.0 / 5.0 + 32.0
            t = f"{low:.0f}–{high:.0f}°F"
        else:
            t = f"{low_c:.0f}–{high_c:.0f}°C"

        descs = buckets[day_key]["descs"]
        desc = max(descs.items(), key=lambda kv: kv[1])[0] if descs else ""
        
        # Format the display string (e.g., "Mon 02/23")
        day_display = datetime.strptime(day_key, "%Y-%m-%d").strftime("%a %m/%d")
        lines.append(f"{day_display}: {t}{(', ' + desc) if desc else ''}")
    return lines

def get_city_from_sheet():
    # Reads a list of cities from Google Sheets (first column).
    # Falls back to ["Charlotte"] if anything fails.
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
        return ["Charlotte", "Marvin, NC", "Mooresville", "Atlanta"]

async def send_telegram_message(message):
    # Sends a message to Telegram AND prints the full content to the terminal.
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
    # Tool function (LangChain-compatible) that fetches current weather for one city.
    # Note: the main flow currently calls OpenWeather directly for richer formatting.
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

# Initialize the DeepSeek model (used for agent/LLM features; not required for basic weather fetch)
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

# Weather update function (single run)
# - Loads cities from Google Sheet
# - Normalizes them via rag_store.json
# - Fetches current weather + optional forecast
# - Sends one combined Telegram message
async def hourly_weather_update():
    """Send weather update for cities from Google Sheet"""
    try:
        rag_store = load_rag_store()
        prefs = get_user_preferences(rag_store)
        forecast_settings = get_forecast_settings(rag_store)
        units = prefs["units"]

        cities = get_city_from_sheet()
        weather_updates = []
        alerts = []
        forecast_sections = []
        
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

            if forecast_settings["enabled"] and city.strip().lower() in forecast_settings["cities"]:
                resp = fetch_5day_forecast(query_city)
                if resp.status_code != 200:
                    try:
                        err = resp.json().get("message", "")
                    except Exception:
                        err = ""
                    if err:
                        forecast_sections.append(f"{display_city}: forecast unavailable (HTTP {resp.status_code}): {err}")
                    else:
                        forecast_sections.append(f"{display_city}: forecast unavailable (HTTP {resp.status_code})")
                else:
                    lines = summarize_5day_forecast(resp.json(), units=units, days=forecast_settings["days"])
                    if lines:
                        forecast_sections.append(f"{display_city} 5-Day Forecast:\n" + "\n".join(lines))
        
        if weather_updates:
            message = "\n".join(weather_updates)
            if alerts:
                message += "\n\n⚠️ Alerts:\n" + "\n".join(alerts)
            if forecast_sections:
                message += "\n\n📅 Forecast:\n" + "\n\n".join(forecast_sections)
            await send_telegram_message(message.strip())
        else:
            await send_telegram_message("No weather data available")
    except Exception as e:
        await send_telegram_message(f"Error getting weather update: {str(e)}")

# Start function (one-shot)
# Creates the Telegram bot, sends a startup message, then sends the weather update.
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

    # Start the continuous update loop
    rag_store = load_rag_store()
    scheduling = get_scheduling_settings(rag_store)
    interval_hours = scheduling["interval_hours"]
    interval_seconds = interval_hours * 3600

    print(f"Starting schedule: updates every {interval_hours} hours ({interval_seconds} seconds).")

    while True:
        # Send weather update
        await hourly_weather_update()
        
        # Reload rag_store and scheduling settings in case they changed
        rag_store = load_rag_store()
        scheduling = get_scheduling_settings(rag_store)
        interval_hours = scheduling["interval_hours"]
        interval_seconds = interval_hours * 3600
        
        print(f"Sleeping for {interval_hours} hours. Next update at ~{datetime.now().timestamp() + interval_seconds}")
        await asyncio.sleep(interval_seconds)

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
