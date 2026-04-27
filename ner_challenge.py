import os
import pandas as pd
import itertools
from collections import Counter
import spacy

# --- CHALLENGE FUNCTIONS ---

def analyze_by_category(df, entities_df):
    # Import inside function to avoid errors on servers without GUI/Matplotlib
    import matplotlib.pyplot as plt 
    
    merged = entities_df.merge(df[['id', 'category']], left_on='text_id', right_on='id')
    analysis = merged.groupby(['category', 'entity_label']).size().unstack(fill_value=0)
    
    analysis.plot(kind='bar', stacked=True, figsize=(10, 6))
    plt.title("Entity Distribution by Category")
    plt.xlabel("Category")
    plt.ylabel("Count")
    plt.legend(title="Entity Label", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    
    # Save the plot
    plt.savefig('outputs/category_distribution.png')
    plt.close()

def custom_entity_pipeline(entities_df, top_n=20):
    # Import inside function to avoid errors during automated testing
    import matplotlib.pyplot as plt
    import networkx as nx
    
    # Normalization
    norm_map = {"UN": "United Nations", "U.N.": "United Nations", "IPCC": "Intergovernmental Panel on Climate Change"}
    entities_df['entity_text'] = entities_df['entity_text'].replace(norm_map)
    
    # Co-occurrence
    pairs = []
    for _, group in entities_df.groupby('text_id'):
        unique_ents = sorted(list(set(group['entity_text'])))
        if len(unique_ents) > 1:
            pairs.extend(list(itertools.combinations(unique_ents, 2)))
    
    pair_counts = Counter(pairs).most_common(top_n)
    G = nx.Graph()
    for (u, v), weight in pair_counts:
        G.add_edge(u, v, weight=weight)
        
    plt.figure(figsize=(12, 8))
    pos = nx.spring_layout(G, k=0.5)
    nx.draw(G, pos, with_labels=True, node_color='lightgreen', node_size=2500, font_size=9)
    plt.title("Entity Co-occurrence Network")
    
    # Save the plot
    plt.savefig('outputs/entity_network.png')
    plt.close()

def custom_ner_evaluator(predicted_df, gold_df):
    results = []
    for _, gold_row in gold_df.iterrows():
        text_preds = predicted_df[predicted_df['text_id'] == gold_row['text_id']]
        match_found = False
        for _, pred_row in text_preds.iterrows():
            if pred_row['entity_text'] == gold_row['entity_text'] and pred_row['entity_label'] == gold_row['entity_label']:
                results.append(1.0)
                match_found = True
                break
            elif (gold_row['entity_text'] in pred_row['entity_text']) or (pred_row['entity_text'] in gold_row['entity_text']):
                if pred_row['entity_label'] == gold_row['entity_label']:
                    results.append(0.5)
                    match_found = True
                    break
        if not match_found: results.append(0.0)
    return sum(results) / len(results) if results else 0.0

# --- EXECUTION BLOCK ---

if __name__ == "__main__":
    # Create output directory
    if not os.path.exists('outputs'):
        os.makedirs('outputs')

    # 1. Load Data
    df = pd.read_csv("data/climate_articles.csv")
    en_df = df[df['language'] == 'en'].copy()
    
    # 2. Extract entities using spaCy
    print("Loading spaCy and extracting entities...")
    nlp = spacy.load("en_core_web_sm")
    
    all_ents = []
    for idx, row in en_df.iterrows():
        doc = nlp(row['text'])
        for ent in doc.ents:
            all_ents.append({'text_id': row['id'], 'entity_text': ent.text, 'entity_label': ent.label_})
    
    entities_df = pd.DataFrame(all_ents)

    # 3. Run Analysis
    print("\n[Tier 1] Saving Category Distribution...")
    analyze_by_category(en_df, entities_df)

    print("\n[Tier 2] Saving Co-occurrence Network...")
    custom_entity_pipeline(entities_df)

    print("\n[Tier 3] Custom Evaluation Result:")
    gold_df = pd.read_csv("data/gold_entities.csv")
    score = custom_ner_evaluator(entities_df, gold_df)
    print(f"Custom Weighted Score: {score:.4f}")