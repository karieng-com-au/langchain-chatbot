from dotenv import load_dotenv
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
import chainlit as cl

load_dotenv()

@cl.on_chat_start
async def on_chat_start():
    global llm
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=1.0,
        max_tokens=None,
        timeout=None,
        max_retries=2
    )
    # llm = ChatOllama(
    #     model="gemma3:270m",
    #     temperature=1.0,
    #     validate_model_on_init=True,
    #     num_predict=256
    # )
    global summary_template
    # summary_template = """
    #     Given an English sentence {sentence}, I want you to translate it:
    #     1. Thai
    #     2. French
    # """
    summary_template = """
    When given a content about a topic {content}, I want you to do two things - summarise the content to one paragraph and give 3 interesting facts about the topic.
    """
    global prompt
    prompt = PromptTemplate.from_template(template=summary_template)

    global chain
    chain = prompt | llm
    await cl.Message(content="Welcome!").send()


@cl.on_message
async def main(message: cl.Message):
    ai_msg = chain.invoke({"content": message.content})
    # Send a response back to the user
    await cl.Message(
        content=ai_msg.content,
    ).send()
