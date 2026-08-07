import os
import json
from datetime import datetime

CHAT_DIR = "chats"
os.makedirs(CHAT_DIR, exist_ok=True)

def chat_id():
    return datetime.now().strftime("%Y%m%d%H%M%S")

def new_chat():
    chat = {
        "id": chat_id(),
        "title": "New Chat",
        "messages": []
    }
    save_chat(chat)
    return chat

def save_chat(chat):
    with open(f"{CHAT_DIR}/{chat['id']}.json", "w", encoding="utf-8") as f:
        json.dump(chat, f, indent=4, ensure_ascii=False)

def load_chat(chat_id):
    path = f"{CHAT_DIR}/{chat_id}.json"
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None

def load_chats():
    chats = []
    for file in sorted(os.listdir(CHAT_DIR), reverse=True):
        if file.endswith(".json"):
            with open(f"{CHAT_DIR}/{file}", "r", encoding="utf-8") as f:
                chats.append(json.load(f))
    return chats

def delete_chat(chat_id):
    path = f"{CHAT_DIR}/{chat_id}.json"
    if os.path.exists(path):
        os.remove(path)

def rename_chat(chat, title):
    chat["title"] = title
    save_chat(chat)

def add_message(chat, role, content):
    chat["messages"].append({
        "role": role,
        "content": content
    })
    save_chat(chat)

def auto_title(chat):
    if len(chat["messages"]) == 1:
        text = chat["messages"][0]["content"].strip()
        chat["title"] = text[:30] + ("..." if len(text) > 30 else "")
        save_chat(chat)