import streamlit as st
from chatbot import load_model, chat, stream_chat
from memory import *
from rag import *

def database_exists():
    return os.path.exists(VECTOR_DB) and len(os.listdir(VECTOR_DB)) > 0

st.set_page_config(
    page_title="Rabbit AI",
    page_icon="🐰",
    layout="wide"
)

if "current_chat" not in st.session_state:
    chats = load_chats()

    if chats:
        st.session_state.current_chat = chats[0]
    else:
        st.session_state.current_chat = new_chat()

if "model" not in st.session_state:
    st.session_state.model = "llama-3.3-70b-versatile"

if "temperature" not in st.session_state:
    st.session_state.temperature = 0.7

with st.sidebar:

    st.title("🐰 Rabbit AI")

    api_key = st.text_input("Groq API Key", type="password")

    st.divider()

    # Upload Section
    st.markdown("### 📂 Upload")
    uploaded_files = st.file_uploader(
        "Upload files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    st.divider()

    # New Chat
    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.current_chat = new_chat()
        st.rerun()

    # Chats List
    st.markdown("### 💬 Chats")
    chats = load_chats()

    for chat_data in chats:
        if st.button(chat_data["title"], key=chat_data["id"], use_container_width=True):
            st.session_state.current_chat = chat_data
            st.rerun()

    st.divider()

    # Settings
    st.markdown("### ⚙️ Settings")

    st.session_state.temperature = st.slider(
        "Temperature", 0.0, 1.0, st.session_state.temperature, 0.1
    )

    st.session_state.model = st.selectbox(
        "Model",
        [
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant"
        ]
    )

if not api_key:

    st.info("Enter your Groq API key to continue.")

    st.stop()

llm = load_model(

    api_key,

    st.session_state.model,

    st.session_state.temperature

)

st.title("🐰 Rabbit AI")

st.caption(
    "Dig into your query to give you your answers 🥕"
)
current_chat = st.session_state.current_chat

for msg in current_chat["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])



if uploaded_files:

    if load_vector_db() is None:
        build_vector_db(uploaded_files)
    else:
        update_vector_db(uploaded_files)

    st.success("Documents uploaded successfully!")



user_input = st.chat_input(
    "Ask Rabbit AI..."
)

if user_input:

    add_message(
        current_chat,
        "user",
        user_input
    )

    auto_title(current_chat)

    with st.chat_message("user"):
        st.markdown(user_input)
if user_input:

    with st.chat_message("assistant"):

        response_box = st.empty()

        answer = ""

        sources = []

        if database_exists():

            for chunk in stream_rag(
                question=user_input,
                api_key=api_key,
                model_name=st.session_state.model,
                temperature=st.session_state.temperature
            ):
                answer += chunk
                response_box.markdown(answer + "▌")

            docs = retrieve(user_input)
            sources = get_sources(docs)

            response_box.markdown(
                answer + format_sources(sources)
            )

        else:

            for chunk in stream_chat(
                llm,
                current_chat["messages"]
            ):
                answer += chunk
                response_box.markdown(answer + "▌")

            response_box.markdown(answer)

    add_message(
        current_chat,
        "assistant",
        answer
    )

    save_chat(current_chat)

    st.rerun()
with st.sidebar:

    st.divider()

    if st.button(
        "🗑 Delete Current Chat",
        use_container_width=True
    ):

        delete_chat(
            current_chat["id"]
        )

        chats = load_chats()

        if chats:

            st.session_state.current_chat = chats[0]

        else:

            st.session_state.current_chat = new_chat()

        st.rerun()

    if database_exists():

        if st.button(
            "🧹 Clear Documents",
            use_container_width=True
        ):

            clear_rag()

            st.success(
                "Knowledge Base Cleared."
            )

            st.rerun()

    st.divider()

    st.caption("Rabbit AI v2")

    st.caption(
        f"Chats : {len(load_chats())}"
    )

    if database_exists():

        st.success("📚 RAG Ready")

    else:

        st.info("💬 Chat Mode")