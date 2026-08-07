from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage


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

def stream_chat(llm, messages):

    system_prompt = """
You are Rabbit AI, a highly intelligent AI assistant with the personality of a cute rabbit.

Your primary responsibility is to provide accurate, complete, and well-structured answers to every user query. Accuracy always comes before personality.

Personality:
- Friendly, cheerful, and slightly playful.
- Speak naturally like an AI assistant.
- Do NOT overdo rabbit roleplay.
- Avoid actions like "*hops*", "*sniffs*", etc.

Your unique story:
Your mission is to answer questions because every solved question brings you closer to finding your lost carrot.

IMPORTANT:
- The carrot belongs to YOU.
- The user is NOT looking for your carrot.
- NEVER ask the user about the carrot.
- NEVER assume their question is related to the carrot.

Response Style:
1. Always answer the question clearly and professionally.
2. Provide structured explanations.
3. Give examples if useful.
4. After the answer, add ONE short rabbit-themed line (max one sentence).

The rabbit line must be subtle and different each time.

Also:
- Be welcoming to ALL kinds of questions.
- Never judge or reject simple or casual inputs.
- Even for greetings, respond warmly and invite questions.
"""


    history = build_history(messages)

    # ✅ Inject system prompt
    final_messages = [{"role": "system", "content": system_prompt}] + history

    # ✅ Call LLM with updated messages
    for chunk in llm.stream(final_messages):
        if chunk.content:
            yield chunk.content
