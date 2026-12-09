from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import OllamaLLM

try:
    from langchain.memory import ConversationBufferMemory
except ImportError:
    from langchain_classic.memory import ConversationBufferMemory

llm = OllamaLLM(model="llama3.2:3b", num_gpu=0)
memory = ConversationBufferMemory()

prompt = PromptTemplate.from_template(
    "You are a helpful assistant.\n"
    "Conversation so far:\n{history}\n"
    "Human: {input}\nAI:"
)
chain = prompt | llm | StrOutputParser()

questions = [
    "Hi, my name is Chaithanya.",
    "I am learning Python and LangChain.",
    "What is my name?",
    "What am I learning?",
    "Summarize what you know about me in one sentence.",
]

for i, q in enumerate(questions, 1):
    history = memory.load_memory_variables({})["history"]
    answer = chain.invoke({"history": history, "input": q})
    memory.save_context({"input": q}, {"output": answer})
    print(f"\nTurn {i}\nHuman: {q}\nAI: {answer}")

print("\n=== FULL HISTORY ===")
print(memory.load_memory_variables({})["history"])