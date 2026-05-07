import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics.pairwise import cosine_similarity
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAME = "bert-base-multilingual-cased"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME).to(device)

df = pd.read_csv('data/climate_articles.csv')
df_en = df[df['language'] == 'en'].head(10)
df_ar = df[df['language'] == 'ar'].head(10)

texts = df_en['text'].tolist() + df_ar['text'].tolist()
languages = ['en'] * 10 + ['ar'] * 10

def get_embeddings(text_list, model, tokenizer):
    inputs = tokenizer(text_list, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    
    last_hidden_states = outputs.last_hidden_state
    attention_mask = inputs['attention_mask']
    
    mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_states.size()).float()
    sum_embeddings = torch.sum(last_hidden_states * mask_expanded, 1)
    sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
    return (sum_embeddings / sum_mask).cpu().numpy()

embeddings = get_embeddings(texts, model, tokenizer)

sim_matrix = cosine_similarity(embeddings)

labels = [f"[{languages[i]}] {texts[i][:40]}..." for i in range(len(texts))]
plt.figure(figsize=(12, 10))
sns.heatmap(sim_matrix, xticklabels=labels, yticklabels=labels, annot=False, cmap='YlGnBu')
plt.title("Cross-Lingual Embedding Similarity (mBERT)")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig("cross_lingual_heatmap.png")
plt.show()

en_en_sim = sim_matrix[0:10, 0:10]
ar_ar_sim = sim_matrix[10:20, 10:20]
en_ar_sim = sim_matrix[0:10, 10:20]

print(f"Average English-English Similarity: {np.mean(en_en_sim[np.triu_indices(10, k=1)]):.4f}")
print(f"Average Arabic-Arabic Similarity: {np.mean(ar_ar_sim[np.triu_indices(10, k=1)]):.4f}")
print(f"Average Cross-lingual (EN-AR) Similarity: {np.mean(en_ar_sim):.4f}")

