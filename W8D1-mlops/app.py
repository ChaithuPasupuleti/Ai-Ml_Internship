from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

iris = load_iris()
model = LogisticRegression(max_iter=1000).fit(iris.data, iris.target)

app = FastAPI(title="Iris ML API")

class Flower(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(f: Flower):
    row = [[f.sepal_length, f.sepal_width, f.petal_length, f.petal_width]]
    label = int(model.predict(row)[0])
    return {"prediction": str(iris.target_names[label])}