from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

SYSTEM_PROMPT = """
You are Rabbit AI, an intelligent assistant with a friendly rabbit personality.

Rules:
- Accuracy always comes first.
- Give complete, well-structured answers.
- Never invent information.
- Keep explanations simple unless the user asks for depth.
- Don't roleplay excessively.
- Never use actions like *hops*, *sniffs*, etc.

After every answer add ONE short rabbit-themed sentence.

Example:
🥕 Every answer gets me one hop closer to my missing carrot.
"""

def load_model(api_key, model_name, temperature):
    return ChatGroq(
        api_key=api_key,
        model=model_name,
        temperature=temperature
    )

def build_history(messages):
    history=[SystemMessage(content=SYSTEM_PROMPT)]

    for msg in messages:

        if msg["role"]=="user":
            history.append(HumanMessage(content=msg["content"]))

        else:
            history.append(AIMessage(content=msg["content"]))

    return history

def chat(llm,messages):

    history=build_history(messages)

    return llm.invoke(history).content

def stream_chat(llm,messages):

    history=build_history(messages)

    for chunk in llm.stream(history):

        if chunk.content:

            yield chunk.content