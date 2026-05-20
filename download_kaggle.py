import kagglehub
import os

os.environ["KAGGLE_USERNAME"] = "yersiniapests"
os.environ["KAGGLE_KEY"] = "7e3dd7b469a7024a10d136aaaec10f60"

path = kagglehub.competition_download("llm-classification-finetuning")
print(f"Downloaded to: {path}")
for f in os.listdir(path):
    fp = os.path.join(path, f)
    print(f"  {f}: {os.path.getsize(fp)} bytes")
