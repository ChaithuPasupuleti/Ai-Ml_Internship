import tiktoken
from llmlingua import PromptCompressor

enc = tiktoken.encoding_for_model("gpt-4o")
context = open("context.txt", encoding="utf-8").read()

compressor = PromptCompressor(
    model_name="microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank",
    use_llmlingua2=True,
    device_map="cpu",
)

result = compressor.compress_prompt(context, rate=0.4)
compressed = result["compressed_prompt"]

open("compressed.txt", "w", encoding="utf-8").write(compressed)

print("Original tokens:  ", len(enc.encode(context)))
print("Compressed tokens:", len(enc.encode(compressed)))