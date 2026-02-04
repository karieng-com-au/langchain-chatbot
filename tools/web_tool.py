from tavily import TavilyClient
from langchain.tools import tool

tavily = TavilyClient()

@tool
def search_web(query: str) -> str:
    """
    Tool that searches over the internet

    Args:
        query: The query to search for

    Returns:
        The search result
    """
    return tavily.search(query=query)

