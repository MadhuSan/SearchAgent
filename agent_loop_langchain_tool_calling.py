from dotenv import load_dotenv
from langsmith import traceable

load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

MAX_ITERATIONS = 10
MODEL = "qwen3:1.7b"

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
    pass

if __name__ == "__main__":
    print("Hello Langchain Agnet (.bind_tools)!")
    print()
    result = run_agent("What is the price of a laptop with a gold discount?")