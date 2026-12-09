"""Streamlit chatbot UI.  Run with:  streamlit run app.py"""

import base64
from pathlib import Path
from typing import Annotated, TypedDict
from uuid import uuid4

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

load_dotenv()

MODEL_NAME = "qwen2.5:0.5b"
SYSTEM_PROMPT = "You are DOBA, a helpful, concise and friendly assistant."
IMAGE_PATH = Path(__file__).parent / "nb6.jpg"
USER_AVATAR, BOT_AVATAR = "🧑‍🚀", "🌌"

st.set_page_config(page_title="DOBA", page_icon="🌌", layout="centered")


# ---------- LangGraph ----------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


@st.cache_resource  # keeps the checkpointer (chat memory) alive across reruns
def get_chatbot():
    llm = ChatOllama(model=MODEL_NAME)

    def chat_node(state: ChatState):
        messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        return {"messages": [llm.invoke(messages)]}

    graph = StateGraph(ChatState)
    graph.add_node("chat_node", chat_node)
    graph.add_edge(START, "chat_node")
    graph.add_edge("chat_node", END)
    return graph.compile(checkpointer=InMemorySaver())


# ---------- Theme ----------
def inject_css():
    bg = base64.b64encode(IMAGE_PATH.read_bytes()).decode()
    st.markdown(
        f"""
<style>
.stApp {{
    background:
        linear-gradient(180deg, rgba(10,8,20,.86) 0%, rgba(10,8,20,.93) 60%, #0a0814 100%),
        url("data:image/jpeg;base64,{bg}") center top / cover fixed no-repeat;
    color: #eaeaf2;
}}
header[data-testid="stHeader"] {{ background: transparent; }}
/* Readable text everywhere */
.stApp p, .stApp li, .stApp label, .stApp span, .stApp h1, .stApp h2, .stApp h3,
[data-testid="stMarkdownContainer"], [data-testid="stChatMessageContent"] {{ color: #eaeaf2; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {{ color: #9a98b5; }}
.doba-pill {{ color: #7fd6f0 !important; }}
/* Bottom bar that holds the chat input (was white) */
[data-testid="stBottom"], [data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] {{ background: transparent !important; }}
div[data-testid="stChatInput"] textarea {{
    color: #eaeaf2 !important; background: transparent !important;
}}
div[data-testid="stChatInput"] textarea::placeholder {{ color: #9a98b5 !important; }}
div[data-testid="stChatInput"] > div {{ background: transparent !important; }}
div[data-testid="stAlert"] {{ background: rgba(58,166,216,.15); border-radius: 12px; }}
#MainMenu, footer {{ visibility: hidden; }}
section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, rgba(20,16,40,.92), rgba(10,8,20,.96));
    border-right: 1px solid rgba(127,214,240,.15);
}}
section[data-testid="stSidebar"] img {{
    border-radius: 14px; border: 1px solid rgba(127,214,240,.35);
    box-shadow: 0 0 24px rgba(58,166,216,.25);
}}
.stButton > button {{
    width: 100%; text-align: left; background: rgba(20,16,40,.7); color: #eaeaf2;
    border: 1px solid rgba(127,214,240,.2); border-radius: 12px; transition: all .15s ease;
}}
.stButton > button:hover {{
    border-color: #e8963a; color: #e8963a; box-shadow: 0 0 14px rgba(232,150,58,.25);
}}
.stButton > button[kind="primary"] {{
    background: linear-gradient(135deg, #3aa6d8, #b04fd0); border: none;
    color: white; font-weight: 600; text-align: center;
}}
div[data-testid="stChatMessage"] {{
    background: rgba(20,16,40,.72); border: 1px solid rgba(127,214,240,.15);
    border-radius: 16px; padding: .9rem 1.1rem; backdrop-filter: blur(6px);
}}
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{
    background: linear-gradient(135deg, rgba(58,166,216,.22), rgba(176,79,208,.18));
    border-color: rgba(58,166,216,.45);
}}
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {{
    border-left: 3px solid #e8963a;
}}
div[data-testid="stChatInput"] {{
    background: rgba(20,16,40,.85); border: 1px solid rgba(127,214,240,.35); border-radius: 16px;
}}
div[data-testid="stChatInput"]:focus-within {{
    border-color: #e8963a; box-shadow: 0 0 16px rgba(232,150,58,.3);
}}
.doba-title {{
    font-size: 2.2rem; font-weight: 800; letter-spacing: .04em; margin: 0;
    background: linear-gradient(90deg, #7fd6f0, #e8963a);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}}
.doba-tagline {{ color: #9a98b5; margin: 0 0 1.2rem 0; }}
.doba-pill {{
    display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .75rem;
    color: #7fd6f0; border: 1px solid rgba(127,214,240,.35); background: rgba(58,166,216,.1);
}}
</style>
""",
        unsafe_allow_html=True,
    )


# ---------- Session helpers ----------
def new_chat():
    thread_id = str(uuid4())
    st.session_state.conversations[thread_id] = "New chat"
    st.session_state.active_thread = thread_id


if "conversations" not in st.session_state:
    st.session_state.conversations = {}  # thread_id -> title
    new_chat()

chatbot = get_chatbot()
config = {"configurable": {"thread_id": st.session_state.active_thread}}
inject_css()

# ---------- Sidebar ----------
with st.sidebar:
    st.image(str(IMAGE_PATH), width="stretch")
    st.markdown("### DOBA")
    st.markdown(f'<span class="doba-pill">{MODEL_NAME}</span>', unsafe_allow_html=True)
    st.write("")
    if st.button("＋ New chat", type="primary"):
        new_chat()
        st.rerun()
    st.caption("CONVERSATIONS")
    for tid, title in reversed(list(st.session_state.conversations.items())):
        label = f"● {title}" if tid == st.session_state.active_thread else title
        if st.button(label, key=f"chat-{tid}"):
            st.session_state.active_thread = tid
            st.rerun()

# ---------- Main ----------
st.markdown('<p class="doba-title">DOBA</p>', unsafe_allow_html=True)
st.markdown('<p class="doba-tagline">Your agentic chatbot, powered by local models</p>', unsafe_allow_html=True)

history = chatbot.get_state(config).values.get("messages", [])
for msg in history:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user", avatar=USER_AVATAR):
            st.markdown(msg.content)
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant", avatar=BOT_AVATAR):
            st.markdown(msg.content)
if not history:
    st.info("Say hello to start a new conversation. ✨")

if prompt := st.chat_input("Message DOBA…"):
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(prompt)

    def token_stream():
        for chunk, meta in chatbot.stream(
            {"messages": [HumanMessage(content=prompt)]}, config=config, stream_mode="messages"
        ):
            if meta.get("langgraph_node") == "chat_node" and chunk.content:
                yield chunk.content

    with st.chat_message("assistant", avatar=BOT_AVATAR):
        try:
            st.write_stream(token_stream())
        except Exception as exc:
            st.error(f"Could not reach `{MODEL_NAME}`. Is Ollama running?\n\n`{exc}`")

    if not history:  # name the chat after its first message
        st.session_state.conversations[st.session_state.active_thread] = " ".join(prompt.split())[:28]
        st.rerun()
