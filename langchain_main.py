import chainlit as cl
from langchain_community.llms import CTransformers
from langchain_core.prompts import PromptTemplate

llm = CTransformers(
    model="TheBloke/Llama-2-7B-Chat-GGUF",
    model_file="llama-2-7b-chat.Q2_K.gguf",
    model_type="llama2",
    max_new_tokens=100
)

prompt_template = """
### System:
You are an AI assistant that gives helpful answers. You answer the questions in a short and concise way.
When you don't know the answer, you don't hallucinate. Just say, you don't know the answer.

### Conversation History:
{history}

### User:
{instruction}

### Response:
"""

prompt = PromptTemplate(
    template=prompt_template,
    input_variables=["instruction", "history"]
)

# LCEL chain
chain = prompt | llm

# Store for session histories as list of tuples: (user_msg, ai_msg)
session_store: dict[str, list[tuple[str, str]]] = {}


def get_history_text(session_id: str) -> str:
    """Format conversation history as readable text for the prompt."""
    if session_id not in session_store or not session_store[session_id]:
        return "(No previous conversation)"

    history_lines = []
    for user_msg, ai_msg in session_store[session_id]:
        history_lines.append(f"User: {user_msg}")
        history_lines.append(f"Assistant: {ai_msg}")
    return "\n".join(history_lines)


def add_to_history(session_id: str, user_msg: str, ai_msg: str):
    """Add a conversation turn to history."""
    if session_id not in session_store:
        session_store[session_id] = []
    session_store[session_id].append((user_msg, ai_msg))
    # Keep only last 10 turns to avoid context overflow
    if len(session_store[session_id]) > 10:
        session_store[session_id] = session_store[session_id][-10:]


@cl.on_chat_start
async def on_chat_start():
    """Initialize a new chat session."""
    cl.user_session.set("session_id", cl.context.session.id)
    await cl.Message(content="Hello! I'm your AI assistant. How can I help you today?").send()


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

    # Get formatted history text
    history_text = get_history_text(session_id)

    # Invoke the chain with history
    response = await cl.make_async(chain.invoke)(
        {"instruction": message.content, "history": history_text}
    )

    # Clean up response (remove extra whitespace)
    response = response.strip()

    # Save this turn to history
    add_to_history(session_id, message.content, response)

    # Update message with response
    msg.content = response
    await msg.update()
