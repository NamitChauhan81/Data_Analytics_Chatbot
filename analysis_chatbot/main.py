import streamlit as st
from langchain_groq import ChatGroq
from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_core.messages import HumanMessage, AIMessage


import pandas as pd
import matplotlib.pyplot as plt
from dotenv import load_dotenv
import io
load_dotenv()
df = pd.read_csv("titanic.csv")


llm = ChatGroq(model ="llama-3.3-70b-versatile")
agent = create_pandas_dataframe_agent(
    llm,
    df,
    agent_type="tool-calling",
    verbose= True,
    allow_dangerous_code= True

)

st.header("Data Anaysis Chatbot")
prompt = st.text_input("Enter the query")

if(st.button("send")):
   with st.chat_message("human"):
    st.markdown(prompt)
  
   with st.chat_message("AI"):
    with st.spinner("Thinking"):
        response = agent.invoke(prompt)
        
        if(response):
          st.markdown(response["output"])  
  
        if "plt" in locals() or "plt" in globals():
         buf = io.BytesIO()
         plt.savefig(buf, format='png')
         buf.seek(0)
         st.image(buf)
         plt.clf()

    
    
                    
