"""
LangChain Fundamentals - Chains & Prompts
Simple chain: PromptTemplate -> OllamaLLM -> StrOutputParser
"""

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import OllamaLLM


def make_chain():
    prompt = PromptTemplate.from_template(
        "You are a helpful tutor. Explain {topic} in 2 simple sentences."
    )
    # num_gpu=0 runs on CPU
    llm = OllamaLLM(model="llama3.2:3b", num_gpu=0)
    parser = StrOutputParser()
    return prompt | llm | parser


def main():
    chain = make_chain()
    topics = ["Python lists", "REST API", "SQL JOIN", "Git branch", "Neural network"]

    for t in topics:
        try:
            print(f"\n--- {t} ---")
            print(chain.invoke({"topic": t}))
        except Exception as e:
            print(f"Failed for '{t}': {e}")


if __name__ == "__main__":
    main()