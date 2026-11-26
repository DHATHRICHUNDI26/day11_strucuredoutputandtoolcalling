
from google import genai
from google.genai import types
from pydantic import BaseModel
import os
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"


# Pydantic model
class ExtractedInvoice(BaseModel):
    invoice_number: str
    customer_name: str
    invoice_date: str
    total_amount: float


# Structured output
invoice_text = """
Invoice Number: INV101
Customer Name: Rahul
Invoice Date: 25-11-2026
Total Amount: 15000
"""

response = client.models.generate_content(
    model=MODEL,
    contents=f"Extract invoice details from this text:\n{invoice_text}",
    config={
        "response_mime_type": "application/json",
        "response_schema": ExtractedInvoice
    }
)

invoice = ExtractedInvoice.model_validate_json(response.text)

print("\n--- STRUCTURED INVOICE OUTPUT ---")
print(invoice.model_dump_json(indent=4))


# Python tool function
def get_exchange_rate(currency: str):
    rates = {
        "USD": 83.5,
        "EUR": 97.0,
        "GBP": 112.0
    }

    return rates.get(currency.upper(), "Currency not supported")


# Declare the tool
tool = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="get_exchange_rate",
            description="Get the exchange rate of a currency against INR",
            parameters={
                "type": "OBJECT",
                "properties": {
                    "currency": {
                        "type": "STRING",
                        "description": "Currency code such as USD, EUR or GBP"
                    }
                },
                "required": ["currency"]
            }
        )
    ]
)


# Send question to Gemini
question = "What is the exchange rate of USD against INR?"

response = client.models.generate_content(
    model=MODEL,
    contents=question,
    config=types.GenerateContentConfig(
        tools=[tool]
    )
)


# Tool call and result
print("\n--- TOOL CALLING OUTPUT ---")

if response.candidates:
    model_content = response.candidates[0].content

    function_calls = [
        part.function_call
        for part in model_content.parts
        if part.function_call
    ]

    if function_calls:
        tool_responses = []

        for function_call in function_calls:
            print("Tool requested:", function_call.name)

            if function_call.name == "get_exchange_rate":
                currency = function_call.args["currency"]

                result = get_exchange_rate(currency)

                print("Python function result:", result)

                tool_responses.append(
                    types.Part.from_function_response(
                        name=function_call.name,
                        response={"result": result},
                    
                    )
                )

        # Send tool result back to Gemini
        if tool_responses:
            final_response = client.models.generate_content(
                model=MODEL,
                contents=[
                    types.Content(
                        role="user",
                        parts=[types.Part(text=question)]
                    ),
                    model_content,
                    types.Content(
                        role="user",
                        parts=tool_responses
                    )
                ],
                config=types.GenerateContentConfig(
                    tools=[tool]
                )
            )

            print("\nGemini Final Response:")
            print(final_response.text)

    else:
        print("No tool call requested.")
        print(response.text)

else:
    print("No response received from Gemini.")
