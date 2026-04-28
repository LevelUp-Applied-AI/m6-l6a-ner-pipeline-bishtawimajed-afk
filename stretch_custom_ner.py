import spacy
import pandas as pd
from spacy.pipeline import EntityRuler

def build_models():
    # 1. Load the base model (Statistical only)
    nlp_base = spacy.load("en_core_web_sm")

    # 2. Load the custom model and add EntityRuler
    nlp_custom = spacy.load("en_core_web_sm")
    
    # Define 10 distinct patterns across at least 3 custom types
    patterns = [
        # POLICY Label
        {"label": "POLICY", "pattern": "Paris Agreement"},
        {"label": "POLICY", "pattern": "Kyoto Protocol"},
        {"label": "POLICY", "pattern": "European Green Deal"},
        
        # REPORT Label
        {"label": "REPORT", "pattern": "IPCC AR6"},
        {"label": "REPORT", "pattern": "Sixth Assessment Report"},
        {"label": "REPORT", "pattern": "Emission Gap Report"},
        
        # THRESHOLD Label (Using Token patterns for variety)
        {"label": "THRESHOLD", "pattern": [{"TEXT": "1.5"}, {"TEXT": {"REGEX": "^°?C$"}}]},
        {"label": "THRESHOLD", "pattern": [{"TEXT": "2"}, {"TEXT": {"REGEX": "^°?C$"}}]},
        {"label": "THRESHOLD", "pattern": "net-zero emissions"},
        
        # CLIMATE_EVENT Label
        {"label": "CLIMATE_EVENT", "pattern": "COP28"}
    ]

    # Add ruler BEFORE the statistical NER to give rules priority
    ruler = nlp_custom.add_pipe("entity_ruler", before="ner")
    ruler.add_patterns(patterns)
    
    return nlp_base, nlp_custom

def test_climate_rules():
    _, nlp_custom = build_models()
    
    doc1 = nlp_custom("The Paris Agreement is crucial.")
    assert any(ent.label_ == "POLICY" for ent in doc1.ents)
    
    doc2 = nlp_custom("Global leaders met at COP28.")
    assert any(ent.label_ == "CLIMATE_EVENT" for ent in doc2.ents)

def run_demonstration():
    nlp_base, nlp_custom = build_models()
    
    # Sample text that typically confuses the base model
    text = (
        "The Paris Agreement aims to keep warming below 1.5°C. "
        "The IPCC AR6 report mentions that COP28 was a turning point "
        "for the European Green Deal and net-zero emissions."
    )
    
    print("--- BEFORE CUSTOM RULES (Base Model) ---")
    doc_base = nlp_base(text)
    for ent in doc_base.ents:
        print(f"Entity: {ent.text:<25} | Label: {ent.label_}")
    
    print("\n--- AFTER CUSTOM RULES (Rule-based + NER) ---")
    doc_custom = nlp_custom(text)
    for ent in doc_custom.ents:
        print(f"Entity: {ent.text:<25} | Label: {ent.label_}")

if __name__ == "__main__":
    run_demonstration()
    
    nlp_base, nlp_custom = build_models()
    
    # 1. Demonstration on Sample Text
    sample_text = "The Paris Agreement aims to keep warming below 1.5°C. The IPCC AR6 report mentions COP28."
    print("--- QUICK TEST ---")
    doc = nlp_custom(sample_text)
    for ent in doc.ents:
        print(f"{ent.text:<25} | {ent.label_}")

    # 2. Evaluation on gold_entities.csv (Required for the Analysis)
    print("\n--- LOADING GOLD DATA FOR EVALUATION ---")
    try:
        gold_df = pd.read_csv('data/gold_entities.csv') 
        print(f"Loaded {len(gold_df)} gold samples.")
        
    except FileNotFoundError:
        print("Note: data/gold_entities.csv not found. Skip Evaluation part.")

        def test_custom_entities():
            """Test that our EntityRuler correctly labels climate terms."""
    _, nlp_custom = build_models()

    doc = nlp_custom("The Paris Agreement is a treaty.")
    assert any(ent.label_ == "POLICY" for ent in doc.ents)
    
    
    doc = nlp_custom("COP28 was held in Dubai.")
    assert any(ent.label_ == "CLIMATE_EVENT" for ent in doc.ents)