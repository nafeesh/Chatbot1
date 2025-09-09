import os
import uuid
from dotenv import load_dotenv


import streamlit as st


from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from  langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables import RunnableWithMessageHistory



load_dotenv()

Model = os.getenv("MODEL_LLAMA3")


system_prompt = "You are an helpfull assistant you need to respond user user question in specific {language}"
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        # ("user", "Question: {question}"),
        MessagesPlaceholder("message_history")
    ]
)


def test():
    st.session_state.llm = ChatOllama(model=Model)


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in st.session_state.session_ids:
        st.session_state.session_ids[session_id] = ChatMessageHistory()
    return st.session_state.session_ids[session_id]


def get_response(language, question):
    session_id = st.session_state.session_id
    chain = prompt | st.session_state.llm | StrOutputParser()

    runnable_msg = RunnableWithMessageHistory(chain, get_session_history, input_messages_key="message_history")
    result = runnable_msg.invoke(
        {"message_history": question, "language": language},
        config={"configurable": {"session_id": session_id}},   
    )

    return result 


def main():

    st.sidebar.title(":rainbow[Chatbot1]")
    st.markdown(":rainbow[I am a cool chatbot i can communicate in your language i remember our past conversations]")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    language = st.sidebar.text_input("Please enter you language", value="English")
    # temprature = st.sidebar.slider("Temprature", min_value=0.0, max_value=1.0, step=0.1)

    question = st.chat_input("Enter your message:")

    if not language:
        st.error('Choose your language', icon="🚨")

    if not question:
        st.error('Enter your message', icon="🚨")

    if question and language:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("User"):
            st.markdown(question)

        with st.chat_message("Assistant"):
            with st.spinner("Wait for it...", show_time=True):
                response = get_response(question, language)
                st.markdown(response)
                st.session_state.messages.append({"role": "assistant", "content": response})




if __name__ == "__main__":

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "session_ids" not in st.session_state:
        st.session_state.session_ids = {}

    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4)

    if "llm" not in st.session_state:
        test()

    main()
