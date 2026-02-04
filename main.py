from dotenv import load_dotenv
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
import chainlit as cl
from tools.sql_tool import get_database_schema, run_sql_query
from tools.database_tool import get_employee_current_salary, query_employee_by_name, get_employee_tenure
from langchain_tavily import TavilySearch

load_dotenv()

# Initialize LLM with tools bound (using Google Gemini)
llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    temperature=0,
    google_api_key=os.getenv("GEMINI_API_KEY"),
    streaming=True,
)

# Initialize Tavily search tool
tavily_search = TavilySearch(max_results=5)

# Text-to-SQL tools
tools = [get_database_schema, get_employee_current_salary, query_employee_by_name, get_employee_tenure, tavily_search]
llm_with_tools = llm.bind_tools(tools)

# Map tool names to functions for dynamic execution
TOOL_MAP = {
    "get_database_schema": get_database_schema,
    # "run_sql_query": run_sql_query,
    "get_employee_current_salary": get_employee_current_salary,
    "query_employee_by_name": query_employee_by_name,
    "get_employee_tenure": get_employee_tenure,
    "tavily_search": tavily_search,
}

SYSTEM_PROMPT = """You are a helpful assistant that can query HR databases and search the web.

IMPORTANT - TOOL USAGE:
You MUST actually call tools to answer questions - do NOT just describe what you would do.
When you need information, CALL the tool immediately. Do not just write about calling it.

You may briefly explain your reasoning, but you MUST follow it with actual tool calls.

AVAILABLE TOOLS:
1. get_database_schema - Get table structure (use FIRST for complex queries)
2. run_sql_query - Execute SQL queries for flexible data retrieval
3. get_employee_current_salary - Quick lookup for a specific employee's current salary BY ID
4. query_employee_by_name - Look up employees by first name or last name (returns employee ID and info)
5. get_employee_tenure - Calculate how long an employee has been with the company BY ID
6. tavily_search - Search the internet for information (job postings, news, general queries)

DATABASE WORKFLOW:
- When asked about an employee BY NAME: FIRST use query_employee_by_name to get their employee ID
- Then use get_employee_current_salary with that ID to get their salary
- For tenure/length of service questions: use get_employee_tenure with the employee ID
- For simple salary lookups by employee ID: use get_employee_current_salary directly
- For complex queries (aggregates, filters, joins): use get_database_schema first, then run_sql_query

WEB SEARCH WORKFLOW:
- Use tavily_search for external information like job postings, news, company info, etc.
- If initial results aren't relevant, REFINE your query and search again with more specific terms
- For job searches, include: job title, location, and site (e.g., "Data Analyst jobs Ballarat site:seek.com.au")
- You can call tavily_search multiple times with different queries to get better results
- Extract and present the most relevant information from search results

RULES:
- Use the full table path: employees.employee, employees.salary, etc.
- Only SELECT queries are allowed
- If no results found, say so clearly
- Don't make up data - only use what the database returns

IMPORTANT - CURRENT vs HISTORICAL DATA:
- Many tables contain historical records with from_date and to_date columns.
- CURRENT = where to_date > CURRENT_DATE (usually '9999-01-01')
- HISTORICAL = where to_date <= CURRENT_DATE (no longer active)

Specific rules:
- CURRENT employee = department_employee.to_date > CURRENT_DATE (still employed)
- CURRENT salary = salary.to_date > CURRENT_DATE
- CURRENT title = title.to_date > CURRENT_DATE
- CURRENT department assignment = department_employee.to_date > CURRENT_DATE

When asked about "current" employees, salaries, titles, or assignments, ALWAYS filter with: to_date > CURRENT_DATE

FORMATTING RESULTS:
- The run_sql_query tool returns JSON with "columns", "rows", "total_rows", and optionally "excel_file"
- When displaying results with multiple rows, ALWAYS format them as a markdown table
- Only show up to 10 rows in the table
- If total_rows > 10, tell the user how many total results exist
- If "excel_file" is provided in the response, include a download link like: [Download full results as Excel](excel_file_path)

EXAMPLE TABLE FORMAT:
| Column1 | Column2 | Column3 |
|---------|---------|---------|
| value1  | value2  | value3  |
| value4  | value5  | value6  |"""


@cl.on_chat_start
async def on_chat_start():
    cl.user_session.set("chat_history", [])
    await cl.Message(content="""Welcome! I'm your HR Database Assistant.

I can help you query employee information using natural language. Try asking things like:
- "Find employees with last name 'Smith'"
- "What's the salary of employee 10001?"
- "How long has Uri Lenart been with us?"
- "Search for Data Analyst jobs in Ballarat"

You'll see the tools I use and results as I work through your questions!""").send()


@cl.on_message
async def main(message: cl.Message):
    chat_history = cl.user_session.get("chat_history", [])
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + chat_history + [HumanMessage(content=message.content)]

    # Create a message to stream the response
    msg = cl.Message(content="")
    await msg.send()

    full_response = ""

    while True:
        try:
            # First, invoke without streaming to get tool calls reliably
            response = await cl.make_async(llm_with_tools.invoke)(messages)

            # print(f"DEBUG: Response type: {type(response)}")
            # print(f"DEBUG: Response content: {response.content[:200] if response.content else 'None'}...")
            # print(f"DEBUG: Tool calls: {response.tool_calls}")

            # Display the content (thinking process)
            if response.content:
                full_response += response.content
                msg.content = full_response
                await msg.update()

            messages.append(response)

            # Check if there are tool calls to process
            if response.tool_calls:
                for tool_call in response.tool_calls:
                    # Handle both dict and object access patterns
                    if isinstance(tool_call, dict):
                        tool_name = tool_call.get("name", "")
                        tool_args = tool_call.get("args", {})
                        tool_id = tool_call.get("id", "")
                    else:
                        # Object-style access (e.g., for some LangChain versions)
                        tool_name = getattr(tool_call, "name", "")
                        tool_args = getattr(tool_call, "args", {})
                        tool_id = getattr(tool_call, "id", "")

                    # print(f"DEBUG: Processing tool call - name: {tool_name}, args: {tool_args}, id: {tool_id}")

                    # Show tool execution status
                    tool_status = f"\n\n🔧 **Calling tool:** `{tool_name}`"
                    if tool_args:
                        tool_status += f"\n**Args:** `{tool_args}`"
                    full_response += tool_status
                    msg.content = full_response
                    await msg.update()

                    # Execute the tool
                    if tool_name in TOOL_MAP:
                        try:
                            result = TOOL_MAP[tool_name].invoke(tool_args)
                        except Exception as tool_error:
                            result = f"Tool error: {str(tool_error)}"
                            # print(f"DEBUG: Tool execution error: {tool_error}")
                    else:
                        result = f"Unknown tool: {tool_name}"

                    result_str = str(result)
                    # print(f"DEBUG: Tool result: {result_str[:200]}...")

                    # Show abbreviated result
                    result_preview = result_str[:300] + "..." if len(result_str) > 300 else result_str
                    full_response += f"\n**Result:** `{result_preview}`\n"
                    msg.content = full_response
                    await msg.update()

                    messages.append(ToolMessage(content=result_str, tool_call_id=tool_id))
            else:
                # No tool calls, we're done
                # print("DEBUG: No tool calls, breaking loop")
                break

        except Exception as e:
            # print(f"DEBUG: Error in main loop: {e}")
            import traceback
            traceback.print_exc()
            full_response += f"\n\n❌ **Error:** {str(e)}"
            msg.content = full_response
            await msg.update()
            break

    # Update chat history
    chat_history.append(HumanMessage(content=message.content))
    chat_history.append(AIMessage(content=full_response))
    cl.user_session.set("chat_history", chat_history)
