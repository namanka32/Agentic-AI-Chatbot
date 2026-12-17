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

graph = graph_builder.compile()

## Streamlit App
import streamlit as st

st.title('🔎 Langgraph Chat with memory and Tool Calling')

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
    response = graph.invoke({'messages': prompt})
    reply = response['messages'][-1].content
    with st.chat_message('assistant'):
        st.markdown(reply)
        st.session_state.messages.append({"role": "assistant", "content": reply})