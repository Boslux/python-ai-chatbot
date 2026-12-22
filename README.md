# ChatBox

A Python terminal chatbot using the Groq API through the OpenAI client. It keeps conversation history, streams replies, and summarizes older messages.

## Setup

1. Install Python 3.14 and Pipenv, then run `pipenv install`.
2. Copy `.env.example` to `.env` and set `GROQ_API_KEY` to your Groq API key. Keep `.env` private.
3. Run `pipenv run python chat_bot.py`. Type `/bye` to exit.

Reported token usage depends on the API returning usage information; the program warns when a request's usage is missing.

The chatbot uses the Hugging Face `meta-llama/Llama-3.1-8B` tokenizer to limit each message to 100 tokens. Loading it may require internet access, access to the gated model, and Hugging Face authentication. This count can differ from the Groq model's reported usage. The chatbot warns when reported usage exceeds 500 tokens; it does not stop further requests.

Run the offline tests with `pipenv run python -m unittest -v`.
