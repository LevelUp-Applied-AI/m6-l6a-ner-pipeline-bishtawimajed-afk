import sys
import os
import pytest
import pandas as pd

# السطور التالية هي الحل: بتعرف بايثون وين مكان ملف ner_challenge.py
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ner_challenge import custom_ner_evaluator

def test_exact_match():
    gold = pd.DataFrame([{'text_id': 1, 'entity_text': 'Google', 'entity_label': 'ORG'}])
    pred = pd.DataFrame([{'text_id': 1, 'entity_text': 'Google', 'entity_label': 'ORG'}])
    assert custom_ner_evaluator(pred, gold) == 1.0

def test_partial_match_credit():
    gold = pd.DataFrame([{'text_id': 1, 'entity_text': 'University of Jordan', 'entity_label': 'ORG'}])
    pred = pd.DataFrame([{'text_id': 1, 'entity_text': 'Jordan', 'entity_label': 'ORG'}])
    assert custom_ner_evaluator(pred, gold) == 0.5

def test_empty_predictions():
    gold = pd.DataFrame([{'text_id': 1, 'entity_text': 'Climate', 'entity_label': 'TOPIC'}])
    pred = pd.DataFrame(columns=['text_id', 'entity_text', 'entity_label'])
    assert custom_ner_evaluator(pred, gold) == 0.0

def test_wrong_label_mismatch():
    gold = pd.DataFrame([{'text_id': 1, 'entity_text': 'Jordan', 'entity_label': 'GPE'}])
    pred = pd.DataFrame([{'text_id': 1, 'entity_text': 'Jordan', 'entity_label': 'PERSON'}])
    assert custom_ner_evaluator(pred, gold) == 0.0

def test_multi_token_entity():
    gold = pd.DataFrame([{'text_id': 1, 'entity_text': 'United Nations Framework', 'entity_label': 'ORG'}])
    pred = pd.DataFrame([{'text_id': 1, 'entity_text': 'United Nations', 'entity_label': 'ORG'}])
    assert custom_ner_evaluator(pred, gold) == 0.5