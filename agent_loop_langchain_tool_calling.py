from dotenv import load_dotenv
from langsmith import traceable

load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

MAX_ITERATIONS = 10
MODEL = "qwen3-1.7b"
model_provider = "ollama"

#----------------Tools(langchain @tool decorator)----------------

@tool
def get_product_price(product: str) -> float:
    """
    Look up the price of a product in the catalog.
    """
    print(f">>executing get product price (product= '{product}')")
    prices = {
        "laptop": "129.99",
        "smartphone": "149.95",
        "headphones": "89.50"
    }
    return prices.get(product.lower(), 0)

@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """
    Apply a discount tier to a price and return the final price.
    """
    print(f">>executing apply discount (price= '{price}', discount_tier= '{discount_tier}')")
    discount_percentages = {
        "bronze": 5,
        "silver": 10,
        "gold": 20
    }
    discount = discount_percentages.get(discount_tier.lower(), 0)
    discounted_price = price * (1 - discount / 100)
    return round(discounted_price, 2)

#----------------Agent Loop----------------

@traceable(name="Langchain Agent Loop")
def run_agent(question:str):
    tools = [get_product_price, apply_discount]
    tools_dict = {tool.name: tool for tool in tools}

    llm = init_chat_model(model=MODEL,  model_provider=model_provider,temperature=0.3)
    llm_with_tools = llm.bind_tools(tools)

    print(f"question: {question}")
    print("=" *60)

    messages = [SystemMessage(
        content = ("You are a helpful shopping assistant." 
        "You have access to product catalog tool and a discount tool" 
        "STRICT RULES:You must follow exactly:" \
        "1. Never guess or assume any product price." 
        "You must call get product price first to get real price of the product." \
        "2. Only call apply discount After you have received a price from get product price."
        "Pass the exact price returned from get product price do not pass made up number"\
        "3. Never calculate discount yourself by applying math"\
        "4. If tier is not given then ask user to which tier to use")
    ),

    HumanMessage(content=question)
    ]

    for iteration in range(1,MAX_ITERATIONS+1):
        print(f"--------Iteration:{iteration}---------")

        ai_message = llm_with_tools.invoke(messages)
        tool_calls = ai_message.tool_calls

        if not tool_calls:
            print(f"\nFinal Answer:{ai_message.content}")
            return ai_message.content
        
        #process only the First tool call - force one tools call per iteration
        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")


        print(f"Tool Selected: {tool_name} with args: {tool_args}")

        tool_to_use = tools_dict.get(tool_name)
        if not tool_to_use:
            raise ValueError(f"Tool '{tool_name}' not found in available tools.")
        
        observation = tool_to_use.invoke(tool_args)
        print(f"Tool Result '{tool_name}': {observation}")

        messages.append(ai_message)
        messages.append(ToolMessage(content=str(observation),tool_call_id=tool_call_id))

    print("Max iterations reached without a final answer.")
    return None

if __name__ == "__main__":
    print("Hello Langchain Agnet (.bind_tools)!")
    print()
    result = run_agent("What is the price of a laptop with a gold discount?")