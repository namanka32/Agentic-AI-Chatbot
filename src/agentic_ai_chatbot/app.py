from dotenv import load_dotenv
load_dotenv()
# from langchain.chat_models import init_chat_model
from langchain_groq import ChatGroq

# model = init_chat_model("google_genai:gemini-3.8-flash")
model = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.7
)

from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages
class State(TypedDict):
    messages: Annotated[list, add_messages]


from langchain_tavily import TavilySearch
search_tool = TavilySearch(max_results=2, topic='general')
tools = [search_tool]

model_with_tools = model.bind_tools(tools)

## Make database connection to save checkpoint
import os
import libsql

class IterableCursor:
    def __init__(self, cursor):
        self._cursor = cursor

    def __iter__(self):
        return iter(self._cursor.fetchall())

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if hasattr(self._cursor, "close"):
            self._cursor.close()

    def __getattr__(self, name):
        return getattr(self._cursor, name)


class IterableConnection:
    def __init__(self, conn):
        self._conn = conn

    def cursor(self, *args, **kwargs):
        return IterableCursor(self._conn.cursor(*args, **kwargs))

    def execute(self, *args, **kwargs):
        return IterableCursor(self._conn.execute(*args, **kwargs))

    def executemany(self, *args, **kwargs):
        return IterableCursor(self._conn.executemany(*args, **kwargs))

    def __getattr__(self, name):
        return getattr(self._conn, name)

conn = libsql.connect(
    database=os.environ["TURSO_DATABASE_URL"],
    auth_token=os.environ["TURSO_AUTH_TOKEN"],
)
conn = IterableConnection(conn)

## Create Checkpoint
from langgraph.checkpoint.sqlite import SqliteSaver
checkpointer = SqliteSaver(conn)
# checkpointer.setup()
checkpointer.is_setup = True

## React Agent
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
graph_builder = StateGraph(State)

def tool_calling_llm(state: State):
    return {'messages': [model_with_tools.invoke(state['messages'])]}

graph_builder.add_node('llmchatbot', tool_calling_llm)
graph_builder.add_node('tools', ToolNode(tools))

graph_builder.add_edge(START, 'llmchatbot')
graph_builder.add_conditional_edges(
    'llmchatbot',
    tools_condition
)
graph_builder.add_edge('tools', 'llmchatbot')

graph = graph_builder.compile(checkpointer=checkpointer)

## Streamlit App
import streamlit as st

st.title('🔎 Langgraph AI Chat with Memory and Tool Calling')

if 'messages' not in st.session_state:
    st.session_state['messages'] = [
        {'role': 'assistant', 'content': 'Hi, I am a chatbot who can search the web. How can I help you?'}
    ]

for msg in st.session_state['messages']:
    with st.chat_message(msg['role']):
        st.markdown(msg['content'])

if prompt := st.chat_input("What's up?"):
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    config = {'configurable': {'thread_id': '1'}}
    response = graph.invoke({'messages': prompt}, config)
    reply = response['messages'][-1].content
    with st.chat_message('assistant'):
        st.markdown(reply)
        st.session_state.messages.append({"role": "assistant", "content": reply})