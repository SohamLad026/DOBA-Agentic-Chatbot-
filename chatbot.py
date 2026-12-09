from langgraph.graph import StateGraph ,START , END
from typing  import Annotated ,TypedDict
import os
from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver
#from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from langchain_core.messages import BaseMessage , HumanMessage
from langgraph.graph.message import add_messages , BaseMessage 
from uuid  import uuid4


load_dotenv()

class ChatState(TypedDict):
    messages : Annotated[list[BaseMessage] , add_messages]
    
#llm = ChatGroq(model="openai/gpt-oss-20b")  
llm = ChatOllama(model="qwen2.5:0.5b")


def chat_node(state:ChatState):
    
    message = state["messages"]
    response = llm.invoke(message)

    return {"messages" : [response]}

def new_chat_config():
    return {"configurable":{"thread_id" : str(uuid4())}}


#Create Graph

graph = StateGraph(ChatState)

#add node
graph.add_node('chat_node' , chat_node)

#add edges
graph.add_edge(START , 'chat_node')
graph.add_edge('chat_node' , END)

checkpointer = InMemorySaver()
chatbot = graph.compile(checkpointer = checkpointer)

#Run chatbot

config = new_chat_config()
while True:

    user_message = input("You: ")

    if user_message.lower() in ['bye' , 'exit' ,'quit']:
        break

    response = chatbot.invoke({"messages":[HumanMessage(content=user_message)]}, config =config)
    print("AI", response["messages"][-1].content)
    print(len(response["messages"]))
    

    
      