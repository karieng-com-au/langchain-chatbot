import os
import chainlit as cl
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

from tools.database_tool import query_employee_by_id

load_dotenv()

# Use Groq (free, fast, supports tool calling)
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY"),
)

# Define the tools the agent can use
tools = [query_employee_by_id]

# Create a prompt template for the agent
prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful AI assistant. You answer questions in a short and concise way.
When you don't know the answer, say so - don't make things up.
When asked about employee information, ALWAYS use the query_employee_by_id tool to get accurate data."""),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

# Create the agent with tools
agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# Store for session chat histories
session_store: dict[str, list] = {}


def get_chat_history(session_id: str) -> list:
    """Get chat history as LangChain message objects."""
    if session_id not in session_store:
        session_store[session_id] = []
    return session_store[session_id]


def add_to_history(session_id: str, user_msg: str, ai_msg: str):
    """Add a conversation turn to history."""
    if session_id not in session_store:
        session_store[session_id] = []
    session_store[session_id].append(HumanMessage(content=user_msg))
    session_store[session_id].append(AIMessage(content=ai_msg))
    # Keep only last 20 messages (10 turns)
    if len(session_store[session_id]) > 20:
        session_store[session_id] = session_store[session_id][-20:]


@cl.on_chat_start
async def on_chat_start():
    """Initialize a new chat session."""
    cl.user_session.set("session_id", cl.context.session.id)
    await cl.Message(content="Hello! I'm your AI assistant. I can help you look up employee information. How can I help you today?").send()


@cl.on_message
async def on_message(message: cl.Message):
    """Handle incoming messages."""
    session_id = cl.user_session.get("session_id")

    # Check if user wants to forget conversation history
    if message.content.strip().lower() == "forget everything":
        if session_id in session_store:
            session_store[session_id] = []
        await cl.Message(content="Uh oh, I've just forgotten our conversation history").send()
        return

    # Show a thinking indicator
    msg = cl.Message(content="")
    await msg.send()

    # Get chat history
    chat_history = get_chat_history(session_id)

    # Invoke the agent with tools
    result = await cl.make_async(agent_executor.invoke)(
        {"input": message.content, "chat_history": chat_history}
    )

    response = result["output"]

    # Save this turn to history
    add_to_history(session_id, message.content, response)

    # Update message with response
    msg.content = response
    await msg.update()
