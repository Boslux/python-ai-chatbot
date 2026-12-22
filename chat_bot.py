import dotenv
import os
import time
from openai import OpenAI
import tiktoken

dotenv.load_dotenv()

# i used openai lib and rotate to groq api and url.
# i dont wanna dependant to gorq so i use openai lib


class ChatBox:
    def __init__(self):

        self. llm = OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url=os.getenv("URL"),
        )

        # system role
        system_content = "you are helpfull system assistant. your name is nediroyun_bot. Introduce yourself in the first message. always give short and helpfull answers"
        self.messages = [
            {

                "role": "system",
                "content": system_content
            }
        ]

        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.usage_incomplete = False

        self.iteration = 0

    def summarize_messages(self):
        if self.iteration % 5 != 0:
            return

        system_messages = [m for m in self.messages if m["role"] == "system"]
        other_messages = [m for m in self.messages if m["role"] != "system"]

        early_messages, last_messages = (
            other_messages[0:5], other_messages[5:])

        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {
                    "role": "system",
                    "content": "Summarize these messages concisely, keeping key fact and decisions"
                }, *early_messages
            ],
        )
        self.track_usage(response.usage)

        summarized_message = {
            "role": "system",
            "content": f'''This is summary of the five early messages:
            {response.choices[0].message.content} 
            '''

        }

        self.messages = [*system_messages,
                         summarized_message, *last_messages]

        print("Summarization was succesfull")

    def trim_messages(self, max_number=4):
        if len(self.messages) < max_number:
            return

        # system_messages=[]
            # for m in self.messages:
            #     if m["role"]=="system":
            #         system_messages.append(m) #append = add
        # there is same thinks
        system_messages = [m for m in self.messages if m["role"] == "system"]

        other_messages = [m for m in self.messages if m["role"] != "system"]

        trimmed_messages = other_messages[-max_number:]
        self.messages = [*system_messages, *trimmed_messages]

    def track_usage(self, usage):
        if usage is None:
            self.usage_incomplete = True
            return
        self.total_tokens += usage.total_tokens
        self.input_tokens += usage.prompt_tokens
        self.output_tokens += usage.completion_tokens

    def bot(self, message):

        # Keep the user's message in the conversation history for context.
        self.messages.append(
            {
                "role": "user",
                "content": message
            })

        # Send the full history so the model can reply in context.
        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=self.messages,
            stream=True,
            stream_options={"include_usage": True})

        response_text = ""
        usage = None
        for chunk in response:
            if chunk.usage:
                usage = chunk.usage
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    print(delta, end="", flush=True)
                    response_text += delta
                    time.sleep(0.05)

        self.track_usage(usage)
        print()
        # Save the reply so later requests retain the conversation.
        self.messages.append({
            "role": "assistant",
            "content": response_text
        })

        self.summarize_messages()

        return response_text

    def chat(self):
        # its tokenizing the all words with the "cl100k_base" dictionary
        encoding = tiktoken.get_encoding("cl100k_base")
        # AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B")
        while True:
            self.iteration += 1

            user_input = input(
                'ask something (type "/bye" to terminate): ').strip().lower()

            if user_input == "/bye":
                print("Good luck")
                break

            # its limited the promp lenght. why we do that, idk but we can. btw actualy i know but its just a joke
            # token_count = len(encoding.encode(user_input))
            # if token_count > 50:
            #     print("your message is exceeded the limit. Try a shorter one, please!")
            #     continue
            # if self.total_tokens > 300:
            #     print("You are speend your all daily tokents")

            self.bot(user_input)

    def report(self):
        for message in self.messages:
            print(message)
        print(f"Reported tokens: {self.total_tokens}")
        if self.usage_incomplete:
            print("Token usage is incomplete: the provider did not report every request.")


def main():
    bot = ChatBox()

    bot.chat()
    bot.report()


if __name__ == '__main__':
    main()
