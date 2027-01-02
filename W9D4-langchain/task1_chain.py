from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="llama3.2:3b", num_gpu=0)

prompt = PromptTemplate.from_template(
    "You are a helpful tutor. Explain {topic} in 2 simple sentences."
)

chain = prompt | llm | StrOutputParser()

topics = [
    "machine learning",
    "recursion",
    "REST API",
    "overfitting",
    "vector database",
]

for i, topic in enumerate(topics, 1):
    print(f"\n--- Input {i}: {topic} ---")
    print(chain.invoke({"topic": topic}))