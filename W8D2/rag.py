import json
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

llm = ChatOllama(model="qwen2.5:3b", temperature=0, num_gpu=0)
emb = OllamaEmbeddings(model="nomic-embed-text", num_gpu=0)
docs = PyPDFLoader("data.pdf").load()

def split(size):
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=size // 10)
    return splitter.split_documents(docs)

def build(size=500, k=3):
    db = Chroma.from_documents(split(size), emb, collection_name=f"c{size}_k{k}")
    return db.as_retriever(search_kwargs={"k": k})

def answer(retriever, question):
    contexts = [d.page_content for d in retriever.invoke(question)]
    prompt = ("Answer using only this context.\n\n" + "\n\n".join(contexts)
              + f"\n\nQuestion: {question}")
    return llm.invoke(prompt).content, contexts

def make_qa(n=10):
    chunks = [c for c in split(1000) if len(c.page_content) > 500]
    step = max(1, len(chunks) // n)
    qa = []
    for chunk in chunks[::step]:
        prompt = ('Write one factual question and its answer from this text. '
                  'Reply as JSON with keys "question" and "answer".\n\n' + chunk.page_content)
        try:
            item = json.loads(llm.bind(format="json").invoke(prompt).content)
            qa.append({"question": str(item["question"]), "answer": str(item["answer"])})
            print(len(qa), item["question"])
        except (json.JSONDecodeError, KeyError):
            continue
        if len(qa) == n:
            break
    with open("qa.json", "w", encoding="utf-8") as f:
        json.dump(qa, f, indent=2)

if __name__ == "__main__":
    make_qa()