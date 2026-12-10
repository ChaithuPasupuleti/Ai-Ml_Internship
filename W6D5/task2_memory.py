from langchain_ollama import OllamaLLM
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.chains import ConversationChain

llm = OllamaLLM(model="llama3.2:3b", num_gpu=0)

memory = ConversationBufferMemory()
conversation = ConversationChain(llm=llm, memory=memory)

turns = [
    "Hi, my name is Chaithanya.",
    "I am studying Electronics and Communication Engineering.",
    "I am learning Python and LangChain.",
    "What is my name?",
    "What am I studying and learning?",
]

for i, text in enumerate(turns, 1):
    print(f"\n--- Turn {i} ---")
    print("User:", text)
    print("AI:", conversation.predict(input=text))

print("\n=== Stored conversation history ===")
print(memory.buffer)