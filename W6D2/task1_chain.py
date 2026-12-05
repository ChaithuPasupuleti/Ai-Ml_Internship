from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="llama3.2:3b", num_gpu=0)  # num_gpu=0 runs on CPU

prompt = PromptTemplate.from_template(
    "You are a helpful tutor. Explain {topic} in 2 simple sentences."
)

parser = StrOutputParser()

chain = prompt | llm | parser

topics = ["Python lists", "Git branches", "REST APIs", "SQL joins", "Neural networks"]

for t in topics:
    print(f"\n--- {t} ---")
    print(chain.invoke({"topic": t}))