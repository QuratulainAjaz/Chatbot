import os
import gradio as gr
from groq import Groq
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("API key not found. Check your .env file.")

# Initialize client
client = Groq(api_key=api_key)

MODEL_NAME = "llama-3.1-8b-instant"

# Chat function (maintains history automatically via Gradio)
def chat_fn(message, history):

    system_prompt = (
        "You are a helpful AI assistant. "
        "Explain answers clearly and step by step."
    )

    messages = [{"role": "system", "content": system_prompt}]

    for user_msg, assistant_msg in history:
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": assistant_msg})

    messages.append({"role": "user", "content": message})

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=0.7,
        max_tokens=500
    )

    return response.choices[0].message.content


# Create Gradio Chat Interface
demo = gr.ChatInterface(
    fn=chat_fn,
    title="Task 5 Chatbot",
    description="Chatbot with conversation history using Groq API"
)

# Launch with public sharing enabled
if __name__ == "__main__":
    demo.launch(share=True)