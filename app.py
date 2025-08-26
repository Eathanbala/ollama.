import streamlit as st
from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.memory import ConversationBufferMemory
import time

# Page configuration
st.set_page_config(
    page_title="Mistral Chat Assistant",
    page_icon="🤖",
    layout="wide"
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory()

# Initialize Ollama with Mistral model
@st.cache_resource
def load_llm():
    try:
        llm = Ollama(
            model="mistral",
            temperature=0.7,
            top_p=0.9,
            num_predict=512
        )
        return llm
    except Exception as e:
        st.error(f"Error loading Mistral model: {e}")
        return None

# Create prompt template
def create_prompt_template():
    template = """You are a helpful english tutor. Use the following conversation history and context to answer the user's question.

Conversation History:
{history}

User Question: {question}

Assistant:"""
    
    return PromptTemplate(
        input_variables=["history", "question"],
        template=template
    )

# Sidebar for configuration
with st.sidebar:
    st.title("⚙️ Configuration")
    st.subheader("Mistral Model Settings")
    
    temperature = st.slider("Temperature", 0.0, 1.0, 0.7, 0.1)
    max_tokens = st.slider("Max Tokens", 128, 2048, 512, 128)
    
    if st.button("Clear Conversation"):
        st.session_state.messages = []
        st.session_state.memory.clear()
        st.rerun()

# Main application
st.title("💬 Mistral Chat Assistant")
st.markdown("Chat with Mistral model powered by Ollama")

# Initialize the model and chain
llm = load_llm()

if llm is None:
    st.error("Could not connect to Ollama. Please make sure Ollama is running and the Mistral model is installed.")
    st.info("To install Mistral: `ollama pull mistral`")
else:
    # Create chain
    prompt_template = create_prompt_template()
    chain = LLMChain(
        llm=llm,
        prompt=prompt_template,
        memory=st.session_state.memory,
        verbose=False
    )

    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    if prompt := st.chat_input("What would you like to ask?"):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate and display assistant response
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""
            
            try:
                # Get response from the chain
                response = chain.run(
                    question=prompt,
                    history=st.session_state.memory.buffer
                )
                
                # Simulate streaming response
                for chunk in response.split():
                    full_response += chunk + " "
                    time.sleep(0.05)
                    message_placeholder.markdown(full_response + "▌")
                
                message_placeholder.markdown(full_response)
                
            except Exception as e:
                st.error(f"Error generating response: {e}")
                full_response = "Sorry, I encountered an error while processing your request."
                message_placeholder.markdown(full_response)
        
        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": full_response})

# Footer
st.sidebar.markdown("---")
st.sidebar.info(
    """
    **Note:** Make sure Ollama is running locally with:
    ```bash
    ollama serve
    ```
    
    And the Mistral model is installed:
    ```bash
    ollama pull mistral
    ```
    """
)