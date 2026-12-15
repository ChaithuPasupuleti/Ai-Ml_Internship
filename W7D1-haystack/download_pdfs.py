import os
import urllib.request
import urllib.error

# Folder to save the PDFs
out_dir = "data"
os.makedirs(out_dir, exist_ok=True)

# Papers to download (name: arXiv ID)
papers = {
    "attention_is_all_you_need": "1706.03762",
    "bert": "1810.04805",
    "rag": "2005.11401",
    "gpt3": "2005.14165",
    "resnet": "1512.03385",
}

for name, arxiv_id in papers.items():
    url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    path = os.path.join(out_dir, f"{name}.pdf")

    try:
        with urllib.request.urlopen(req) as response, open(path, "wb") as f:
            f.write(response.read())
        print(f"Downloaded {name}")
    except urllib.error.HTTPError as e:
        print(f"HTTP error for {name}: {e.code}")
    except urllib.error.URLError as e:
        print(f"URL error for {name}: {e.reason}")