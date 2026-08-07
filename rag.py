import os

def database_exists():
    index = os.path.join(VECTOR_DB, "index.faiss")
    return os.path.exists(index)

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

UPLOAD_DIR = "uploads"
VECTOR_DB = "vector_db"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(VECTOR_DB, exist_ok=True)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

def save_files(files):
    paths = []

    for file in files:

        path = os.path.join(UPLOAD_DIR, file.name)

        with open(path, "wb") as f:
            f.write(file.getbuffer())

        paths.append(path)

    return paths


def load_file(path):

    ext = os.path.splitext(path)[1].lower()

    if ext == ".pdf":
        return PyPDFLoader(path).load()

    if ext == ".docx":
        return Docx2txtLoader(path).load()

    if ext == ".txt":
        return TextLoader(path, encoding="utf-8").load()

    return []


def load_documents(paths):

    docs = []

    for path in paths:

        docs.extend(load_file(path))

    return docs


def build_vector_db(files):

    paths = save_files(files)

    docs = load_documents(paths)

    chunks = splitter.split_documents(docs)

    db = FAISS.from_documents(
        chunks,
        embeddings
    )

    db.save_local(VECTOR_DB)

    return db


def load_vector_db():

    index = os.path.join(VECTOR_DB, "index.faiss")

    if not os.path.exists(index):
        return None

    return FAISS.load_local(
        VECTOR_DB,
        embeddings,
        allow_dangerous_deserialization=True
    )


def update_vector_db(files):

    db = load_vector_db()

    if db is None:
        return build_vector_db(files)

    paths = save_files(files)

    docs = load_documents(paths)

    chunks = splitter.split_documents(docs)

    db.add_documents(chunks)

    db.save_local(VECTOR_DB)

    return db
from langchain_core.messages import HumanMessage
from RabbitAI.RabbitAI.chatbot import load_model

def retrieve(query, k=4):

    db = load_vector_db()

    if db is None:
        return []

    return db.similarity_search(query, k=k)


def build_context(docs):

    return "\n\n".join(
        [doc.page_content for doc in docs]
    )


def get_sources(docs):

    sources = []

    seen = set()

    for doc in docs:

        file = os.path.basename(
            doc.metadata.get("source", "Unknown")
        )

        page = doc.metadata.get("page", "-")

        key = (file, page)

        if key not in seen:

            seen.add(key)

            sources.append(
                {
                    "file": file,
                    "page": page
                }
            )

    return sources


def ask_rag(
    question,
    api_key,
    model_name,
    temperature
):

    docs = retrieve(question)

    if not docs:

        return (
            "I couldn't find any relevant information in the uploaded documents.",
            []
        )

    context = build_context(docs)

    prompt = f"""
You are Rabbit AI.

Answer ONLY from the given context.

If the answer isn't present, clearly say so.

Context:
{context}

Question:
{question}
"""

    llm = load_model(
        api_key,
        model_name,
        temperature
    )

    response = llm.invoke(
        [HumanMessage(content=prompt)]
    )

    return response.content, get_sources(docs)


def stream_rag(
    question,
    api_key,
    model_name,
    temperature
):

    docs = retrieve(question)

    if not docs:

        yield "I couldn't find any relevant information in the uploaded documents."
        return

    context = build_context(docs)

    prompt = f"""
You are Rabbit AI.

Answer ONLY from the given context.

Context:
{context}

Question:
{question}
"""

    llm = load_model(
        api_key,
        model_name,
        temperature
    )

    for chunk in llm.stream(
        [HumanMessage(content=prompt)]
    ):

        if chunk.content:

            yield chunk.content


def format_sources(sources):

    if not sources:
        return ""

    text = "\n\n---\n\n📚 **Sources**\n"

    for source in sources:

        text += f"\n• {source['file']} (Page {source['page']})"

    return text


def clear_rag():

    if os.path.exists(UPLOAD_DIR):

        for file in os.listdir(UPLOAD_DIR):

            os.remove(
                os.path.join(
                    UPLOAD_DIR,
                    file
                )
            )

    if os.path.exists(VECTOR_DB):

        for file in os.listdir(VECTOR_DB):

            os.remove(
                os.path.join(
                    VECTOR_DB,
                    file
                )
            )