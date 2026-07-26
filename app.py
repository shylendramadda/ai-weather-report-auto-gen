import asyncio
import os
import requests
from typing import Annotated

from dotenv import load_dotenv

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_core.models import ModelInfo
from autogen_core.tools import FunctionTool

load_dotenv()

# ================= API KEYS =================
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY")

if not GROQ_API_KEY or not WEATHER_API_KEY:
    print("API Key not found. Please set in .env file")

# ================= WEATHER FUNCTION =================
def get_weather(city: Annotated[str, "City name"]) -> str:
    """Get weather for a city"""
    try:
        city = city.strip().title()

        url = "https://api.openweathermap.org/data/2.5/weather"

        params = {
            "q": city,
            "appid": WEATHER_API_KEY,
            "units": "metric"
        }

        response = requests.get(url, params=params, timeout=10)
        data = response.json()

        # ✅ FIX: Proper API validation
        if str(data.get("cod")) != "200":
            return f"Error: {data.get('message', 'City not found')}"

        temp = data["main"]["temp"]
        feels_like = data["main"]["feels_like"]
        humidity = data["main"]["humidity"]
        condition = data["weather"][0]["description"]
        wind = data["wind"]["speed"]

        return (
            f"\nWeather in {city}:\n"
            f"🌡 Temperature: {temp}°C (feels like {feels_like}°C)\n"
            f"🌥 Condition: {condition}\n"
            f"💧 Humidity: {humidity}%\n"
            f"💨 Wind Speed: {wind} m/s\n"
        )

    except requests.exceptions.RequestException as e:
        return f"Error: {str(e)}"


# ================= MODEL SETUP =================
groq_capabilities = ModelInfo(
    vision=False,
    function_calling=True,
    json_output=True
)

model_client = OpenAIChatCompletionClient(
    model="llama-3.3-70b-versatile",
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1",
    model_capabilities=groq_capabilities
)

# ================= AGENT =================
weather_agent = AssistantAgent(
    name="weather_agent",
    model_client=model_client,
    tools=[FunctionTool(get_weather, description="Get weather for a city")],
    system_message=(
        "You are a weather assistant.\n"
        "When user asks about weather, ALWAYS use the get_weather tool.\n"
        "Then explain the result clearly."
    )
)

# ================= RUN =================
async def run():
    print("=== 🌦 Weather Assistant ===\n")

    while True:
        # 🔥 Dynamic input from user
        city = input("Enter city name (or type 'exit'): ")

        if city.lower() == "exit":
            print("Goodbye!")
            break

        task = f"What's the weather in {city}?"

        termination = MaxMessageTermination(max_messages=4)

        team = RoundRobinGroupChat(
            [weather_agent],
            termination_condition=termination
        )

        result = await team.run(task=task)

        for message in result.messages:
            if message.source == "weather_agent":
                print(f"Assistant: {message.content}")


if __name__ == "__main__": 
  asyncio.run(run())
