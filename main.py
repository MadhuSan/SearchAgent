from dotenv import load_dotenv

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from tavily import TavilyClient

tavily = TavilyClient()

@tool
def search(query: str) -> str:
    """
    Tool that searches over internet
    Args:
        query: The query to search for
    Returns:
        The search results
    """
    print(f"Searching for '{query}'...")
    return tavily.search(query)

llm = ChatOllama(model="gemma4:e2b", temperature=0.3)
tools = [search]
agent = create_agent(model=llm, tools=tools)


def main():
    print("Welcome to the Search Agent!")
    result = agent.invoke({"messages":[HumanMessage(content="Search for three latest posted AI Tranformation Engineer leadership or workflow automation leadership jobs for 19 years experience in Bengaluru")]})
    print(result)

if __name__ == "__main__":
    main()