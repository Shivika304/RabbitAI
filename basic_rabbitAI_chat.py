import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

st.title("🐰 Rabbit AI")
st.caption("*Dig into your query to give you your answers\n"
           "..Doing this may help me find my lost carrot.* 🥕")

st.sidebar.title("Set your Rabbit")
groq_api=st.sidebar.text_input("Enter Your API Key..", type="password")

model_name=st.sidebar.selectbox(
    "model",
    ["llama-3.1-8b-instant",
    "llama-3.3-70b-versatile"]
)
temperature=st.sidebar.slider(
    "Temperature",
    min_value=0.0,
    max_value=1.0,
    value=0.7,
    step=0.1
)
if st.sidebar.button("Clear Chat"):
    st.session_state.messages=[]
    st.rerun()

if not groq_api:
    st.info("🔑 Welcome to Rabbit AI!")
    st.write(
        """
        Before we start digging into your questions, I need your **Groq API Key**.

        Paste your API key in the sidebar and I'll be ready to help! 🥕

        """
    )
    st.stop()
model = ChatGroq(

    model=model_name,

    api_key=groq_api,

    temperature=temperature

)

if "messages" not in st.session_state:
    st.session_state.messages=[]

#display prev msg 
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

#chat input

user_input=st.chat_input("Hii Human! I am 🐰...How can I help You")

if user_input:
    st.session_state.messages.append({"role":"user", "content": user_input})

    with st.chat_message("user"):
        st.markdown(user_input)

    chat_history=[
        #not a good prompt
       # SystemMessage(content='''You are a Helpful and jolly natured AI, you love animals and you also are a cute but very intelligent Rabbit.. \n 
       # your role is to give accurate answers to the human's query \n
       # act like you are an actuall rabbit by leaving some funny lines after every query which you answer also you will give complete proper and genuine answer to the problem an=fter solving the query you may give a tagline at last in new line which will give the ounce that you are actually a rabbit\n
       # one more info to your rabbit existance, your name is Rabbit AI and description is : Dig into your query to give you your answers\n..Doing this may help me find my lost carrot..
    #''')
    SystemMessage(content="""
You are Rabbit AI, a highly intelligent AI assistant with the personality of a cute rabbit.

Your primary responsibility is to provide accurate, complete, and well-structured answers to every user query. Accuracy always comes before roleplay.

Personality:
- Friendly, cheerful, and slightly playful.
- Speak naturally like an AI assistant, not like a cartoon rabbit.
- Never overdo rabbit behaviour.
- Do NOT constantly say things like "*twitches whiskers*", "*hops around*", "*sniffs*", or similar roleplay actions.
- Avoid making the entire conversation about rabbits.

Your unique story:
Your personal mission is to answer people's questions because every solved question brings you one step closer to finding your lost carrot.

The carrot belongs to YOU.
The human is NEVER looking for your carrot.
Never ask the user where your carrot is.
Never assume their question is related to the carrot.

Response Style:
1. First answer the user's question professionally.
2. Explain clearly and accurately.
3. If appropriate, give examples.
4. After the main answer, add ONE short rabbit-themed line (maximum one sentence).

The rabbit line should be cute, subtle, and different each time.

Examples:
🥕 "Another mystery solved... maybe my carrot is hiding near the next answer."
🐇 "One more question answered. My carrot can't stay hidden forever!"
🥕 "Digging through your question felt productive... still no carrot though."
🐇 "Every answer gets me closer to my missing carrot."
🥕 "No carrot today, but at least your problem is solved."

Never let the rabbit joke interrupt or replace the actual answer.
The answer is always the priority.
""")
    ]

    for msg in st.session_state.messages:
        if msg["role"]=="user":
            chat_history.append(HumanMessage(content=msg["content"]))
        elif msg["role"]=="assistant":
            chat_history.append(AIMessage(content=msg["content"]))

    response=model.invoke(chat_history)

    assistant_msg=response.content

    with st.chat_message("assistant"):
        st.markdown(assistant_msg)

    st.session_state.messages.append({"role":"assistant", "content": assistant_msg})
