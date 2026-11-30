from langgraph.graph import StateGraph ,START , END
from typing  import Annotated ,TypedDict
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage , HumanMessage
from langgraph.graph.message import add_messages , BaseMessage 

load_dotenv()

class ChatState(TypedDict):
    messages : Annotated[list[BaseMessage] , add_messages]
    
llm = ChatGroq(model="openai/gpt-oss-20b")   


def chat_node(state:ChatState):
    
    message = state["messages"]
    response = llm.invoke(message)

    return {"messages" : [response]}


#Create Graph

graph = StateGraph(ChatState)

#add node
graph.add_node('chat_node' , chat_node)

#add edges
graph.add_edge(START , 'chat_node')
graph.add_edge('chat_node' , END)

chatbot = graph.compile()

#Run chatbot

while True:
    
    user_message = input("You: ")

    if user_message.lower() in ['bye' , 'exit' ,'quit']:
        break

    response = chatbot.invoke({"messages":[HumanMessage(content=user_message)]})
    print("AI", response["messages"][-1].content)
    

    
      