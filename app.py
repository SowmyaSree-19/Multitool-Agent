import streamlit as st
from openai import OpenAI
import requests
import json
import yfinance as yf

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Multitool Agent Assistant",
    page_icon="🤖",
    layout="wide"
)

# ---------------- OLLAMA CLIENT ----------------

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

# ---------------- TOOLS ----------------

def get_weather(city):
    try:
        url = f"https://wttr.in/{city}?format=%C+%t"
        response = requests.get(url, timeout=10)

        if response.status_code == 200:
            return f"The weather in {city} is {response.text}"

        return "Unable to get weather data."

    except Exception as e:
        return f"Weather Error: {str(e)}"


def get_stock_price(symbol):
    try:
        stock = yf.Ticker(symbol)

        info = stock.fast_info

        price = info.get("lastPrice")

        if price:
            return f"{symbol} current stock price is ${price:.2f}"

        return f"Unable to get stock price for {symbol}"

    except Exception as e:
        return f"Stock Error: {str(e)}"


available_tools = {
    "get_weather": get_weather,
    "get_stock_price": get_stock_price
}

# ---------------- SYSTEM PROMPT ----------------

SYSTEM_PROMPT = """
You are a helpful AI assistant.

Available tools:

1. get_weather(city)
2. get_stock_price(symbol)

Stock ticker mappings:
NVIDIA -> NVDA
Apple -> AAPL
Microsoft -> MSFT
Tesla -> TSLA
Amazon -> AMZN
Google -> GOOGL
Meta -> META

Always respond ONLY in JSON.

Tool call format:

{
  "step":"action",
  "function":"get_stock_price",
  "input":"NVDA"
}

Final answer format:

{
  "step":"output",
  "content":"NVIDIA current stock price is $150"
}
"""

# ---------------- SESSION STATE ----------------

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        }
    ]

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ---------------- AGENT ----------------

def run_agent(query):

    messages = st.session_state.messages

    messages.append(
        {
            "role": "user",
            "content": query
        }
    )

    for _ in range(5):

        try:

            response = client.chat.completions.create(
                model="qwen2.5-coder:3b",
                messages=messages,
                temperature=0
            )

            assistant_reply = (
                response.choices[0]
                .message.content
                .strip()
            )

            try:
                parsed = json.loads(assistant_reply)

            except json.JSONDecodeError:
                return assistant_reply

            messages.append(
                {
                    "role": "assistant",
                    "content": assistant_reply
                }
            )

            if parsed.get("step") == "action":

                tool_name = parsed.get("function")
                tool_input = parsed.get("input")

                if tool_name in available_tools:

                    result = available_tools[tool_name](
                        tool_input
                    )

                    messages.append(
                        {
                            "role": "user",
                            "content": json.dumps(
                                {
                                    "step": "observe",
                                    "output": result
                                }
                            )
                        }
                    )

                    continue

                return f"Unknown tool: {tool_name}"

            elif parsed.get("step") == "output":

                return parsed.get(
                    "content",
                    "No content returned."
                )

        except Exception as e:
            return f"Error: {str(e)}"

    return "Agent stopped after too many iterations."

# ---------------- UI ----------------

st.title("🤖 Multitool Agent Assistant")

prompt = st.chat_input(
    "Ask about weather, stocks, or anything..."
)

if prompt:

    st.session_state.chat_history.append(
        ("user", prompt)
    )

    with st.spinner("Thinking..."):
        answer = run_agent(prompt)

    st.session_state.chat_history.append(
        ("assistant", answer)
    )

# ---------------- CHAT DISPLAY ----------------

for role, message in st.session_state.chat_history:

    with st.chat_message(role):
        st.write(message)