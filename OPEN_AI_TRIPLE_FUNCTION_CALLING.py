from dotenv import load_dotenv
import requests
import yfinance as yf
import smtplib
import json
import pandas as pd
import numpy as np
from openai import OpenAI
import os
import warnings
import contextlib
import io

load_dotenv()

# --- Function 1: Detailed Weather ---
def get_detailed_weather(latitude, longitude, daily, hourly,
                         current, timezone, past_days,
                         temporal_resolution):
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "daily": ",".join(daily),
        "hourly": ",".join(hourly),
        "current": ",".join(current),
        "timezone": timezone,
        "past_days": past_days,
        "temporal_resolution": temporal_resolution,
    }
    response = requests.get(url, params=params)
    repos = dict(response.json())
    return repos

# ---------- HELPER TO CONVERT DATA FROM THE YFINANCE TO JSON----------
def safe_json(obj):
    """Recursively convert data into JSON-safe types"""
    # Handle pandas DataFrame and Series
    if isinstance(obj, pd.DataFrame):
        return safe_json(obj.to_dict())
    elif isinstance(obj, pd.Series):
        return safe_json(obj.to_dict())

    # Handle numpy types
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    if isinstance(obj, (np.bool_)):
        return bool(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()

    # Handle dictionary keys & values
    if isinstance(obj, dict):
        new_dict = {}
        for k, v in obj.items():
            if not isinstance(k, (str, int, float, bool, type(None))):
                k = str(k)
            new_dict[str(k)] = safe_json(v)
        return new_dict

    # Handle list and tuple
    if isinstance(obj, (list, tuple)):
        return [safe_json(x) for x in obj]

    return obj

# --- Function 2: Stock Prices and detailed company finance data (FIXED) ---
def get_financial_data(
    tickers: list,
    data_type: str,
    period: str,
    interval: str,
    options_expiry: str
):
    results = {}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                # ----------- STOCK RELATED -----------
                if data_type == "price_history":
                    data = yf.download(tickers, period=period, interval=interval, progress=False)
                    results = safe_json(data)

                elif data_type == "info":
                    results = {ticker: safe_json(yf.Ticker(ticker).info) for ticker in tickers}

                elif data_type == "calendar":
                    results = {ticker: safe_json(yf.Ticker(ticker).calendar) for ticker in tickers}

                elif data_type == "analyst_price_targets":
                    results = {ticker: safe_json(yf.Ticker(ticker).analyst_price_targets) for ticker in tickers}

                elif data_type == "quarterly_income_stmt":
                    results = {ticker: safe_json(yf.Ticker(ticker).quarterly_income_stmt) for ticker in tickers}

                elif data_type == "options_chain":
                    ticker = tickers[0]
                    t = yf.Ticker(ticker)
                    expiry = options_expiry or (t.options[0] if t.options else None)
                    if expiry:
                        results = safe_json(t.option_chain(expiry)._asdict())
                    else:
                        results = {"error": "No options available"}

                else:
                    results = {"error": "Invalid or unsupported data_type"}

    except Exception as e:
        results = {"error": str(e)}

    return results

# --- Function 3: Send Email(s) ---
def send_email(sender_email: str, receiver_email: str, subject: str, body: str):
    MY_EMAIL = os.getenv("MY_EMAIL")
    MY_PASSWORD = os.getenv("MY_PASSWORD")

    with smtplib.SMTP("smtp.gmail.com", 587) as connection:
        connection.starttls()
        connection.login(MY_EMAIL, MY_PASSWORD)
        connection.sendmail(
            from_addr=sender_email,
            to_addrs=receiver_email,
            msg=f"Subject:{subject}\n\n{body}"
        )

# Initialize OpenAI client
client = OpenAI()

# --- Tools Schema ---
tools = [
    {
        "type": "function",
        "name": "get_detailed_weather",
        "description": "Fetch detailed weather forecast including daily, hourly, current parameters, and other configurations.",
        "parameters": {
            "type": "object",
            "properties": {
                "latitude": {"type": "number", "description": "Latitude of the location in decimal degrees."},
                "longitude": {"type": "number", "description": "Longitude of the location in decimal degrees."},
                "daily": {"type": "array", "items": {"type": "string"}, "description": "List of daily weather variables."},
                "hourly": {"type": "array", "items": {"type": "string"}, "description": "List of hourly weather variables."},
                "current": {"type": "array", "items": {"type": "string"}, "description": "List of current weather variables."},
                "timezone": {"type": "string", "description": "Time zone for the forecast."},
                "past_days": {"type": "integer", "description": "Number of past days to include."},
                "temporal_resolution": {"type": "string", "description": "Temporal resolution of the data."}
            },
            "required": ["latitude", "longitude", "daily", "hourly", "current", "timezone", "past_days", "temporal_resolution"],
            "additionalProperties": False
        },
        "strict": True
    },
    {
        "type": "function",
        "name": "get_financial_data",
        "description": "Retrieve financial data including stable yfinance endpoints (price, info, calendar, analyst_price_targets, quarterly_income_stmt, options_chain).",
        "parameters": {
            "type": "object",
            "properties": {
                "tickers": {"type": "array", "items": {"type": "string"}, "description": "List of tickers"},
                "data_type": {"type": "string", "enum": ["price_history","info","calendar","analyst_price_targets","quarterly_income_stmt","options_chain"], "description": "Choose type of data"},
                "period": {"type": "string","description": "Used in price_history"},
                "interval": {"type": "string","description": "Used in price_history"},
                "options_expiry": {"type": "string","description": "Used in options_chain"},
            },
            "required": ["tickers","data_type","period","interval","options_expiry"],
            "additionalProperties": False
        },
        "strict": True
    },
    {
        "type": "function",
        "name": "send_email",
        "description": "Send an email from a given sender to a given recipient(s) with a subject and message.",
        "parameters": {
            "type": "object",
            "properties": {
                "sender_email": {"type": "string", "description": "The sender email address."},
                "receiver_email": {"type": "string", "description": "The recipient email address."},
                "subject": {"type": "string", "description": "Email subject line."},
                "body": {"type": "string", "description": "Body of the email message."}
            },
            "required": ["sender_email","receiver_email","subject","body"],
            "additionalProperties": False
        }
    }
]

FILE_PATH = "data.json"

conversation = []

if os.path.exists(FILE_PATH) and os.path.getsize(FILE_PATH) > 0:
    with open(FILE_PATH, "r") as file:
        data = json.load(file)
        conversation.extend(data)
else:
    conversation = []

def call_function(name, args):
    if name == "get_detailed_weather":
        return get_detailed_weather(**args)
    if name == "get_financial_data":
        return get_financial_data(**args)
    if name == "send_email":
        return send_email(**args)
    return {"error": f"Unknown function {name}"}

def my_query(query: str):
    # Append system + user roles together as a single input batch
    conversation.append({
        "role": "system",
        "content": (
            "You are a smart assistant capable of retrieving weather forecasts, "
            "fetching financial market data using stable yfinance endpoints, "
            "and sending emails on behalf of the user. "
            "Use the provided functions strictly when needed and respond concisely."
        )
    })
    conversation.append({"role": "user", "content": query})

    response = client.responses.create(
        model="gpt-4o",
        input=conversation,
        tools=tools,
    )

    for tool_call in response.output:
        if tool_call.type != "function_call":
            continue

        name = tool_call.name
        args = json.loads(tool_call.arguments)

        result = call_function(name, args)

        conversation.append({
            "type": tool_call.type,
            "name": tool_call.name,
            "arguments": tool_call.arguments,
            "call_id": tool_call.call_id
        })
        conversation.append({
            "type": "function_call_output",
            "call_id": tool_call.call_id,
            "output": json.dumps(result, indent=4)
        })

        response_2 = client.responses.create(
            model="gpt-4o",
            input=conversation,
            tools=tools,
        )

        conversation.append({"role": "assistant", "content": response_2.output_text})
        with open(FILE_PATH, "w") as chat_data_file:
            json.dump(conversation, chat_data_file, indent=4)
        return response_2.output_text

    conversation.append({"role": "assistant", "content": response.output_text})
    with open(FILE_PATH, "w") as chat_data_file:
        json.dump(conversation, chat_data_file, indent=4)
    return response.output_text



# EXAMPLE QUERIES TO TEST THE SYSTEM'S CAPABILITIES.

print("\n")    
# print(my_query("what is a boy?"))
# print(my_query("my name is Daniel, and i love singing"))
# print(my_query("my name is Daniel, what is a girl?"))
# print(my_query("What is my name again?"))
# print(my_query("So you said you were going to give me a song recommendation"))
# print(conversation)
# print("\n")
# print(my_query("What's the weather like in Abuja today?"))
# print(my_query("Yes, i would like to know the windspeed and relative humidity"))
print(my_query("Try again"))

# print(my_query("What is the weather forecast for Paris?"))
# print(conversation)
# print("\n")
# print(my_query("What is the stock market price for Amazon?"))
# print(my_query("Can you send an email from igbosky45@gmail.com to igbokwedanielc@gmail.com saying hi?"))
# print(my_query("Can you send an email from igbosky45@gmail.com to igbokwelarry70@gmail.com saying hi, how are you, hope you have eaten?"))
# print("\n")
# print(conversation)

# print("\n")
# print(my_query("What is my name again?"))
# print(my_query("please tell me a short story?"))
# print(my_query("What is my name again?"))
# print(my_query("What is the current stock market price of Facebook?"))
# print(my_query("What's the weather like in Paris today?"))
# print(my_query("Get stock prices for AAPL and MSFT"))
# print(my_query("What is my name again?"))
# print(my_query("What's the weather like in Abuja today?"))
# print(my_query("What is a smart phone?"))
# print(my_query("What is the stock prize for Facebook?"))
# print(my_query("Get me the temperature of lagos"))
# print(my_query("Can you send an email from igbosky45@gmail.com to ransomonwuka@gmail.com saying we have a meeting by 2"))

print("\n")
