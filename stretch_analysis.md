# Stretch Assignment Analysis: Custom NER Rules

## Impact of Custom EntityRuler
The integration of a custom `EntityRuler` significantly improved the extraction of climate-specific terminology. In the base model, terms like **Paris Agreement** were vaguely classified as `EVENT`, and **European Green Deal** was misidentified as an `ORG`. Crucially, technical terms like **IPCC AR6** and **COP28** were completely ignored by the statistical model. 

After adding the custom rules, these entities were correctly captured with domain-specific labels: `POLICY`, `REPORT`, and `CLIMATE_EVENT`. 

## Before vs. After Comparison
| Entity | Base Label | Custom Label | Result |
|--------|------------|--------------|--------|
| Paris Agreement | EVENT | POLICY | More Precise |
| IPCC AR6 | None | REPORT | New Discovery |
| COP28 | None | CLIMATE_EVENT| New Discovery |
| net-zero emissions| None | THRESHOLD | New Discovery |

## Noise and Qualitative Assessment
The rules helped recover missing entities without introducing significant noise. However, by placing the `EntityRuler` before the `ner` component, we ensured that our specific climate patterns took priority. For example, "Paris Agreement" is now strictly a `POLICY` rather than a generic `EVENT` or `FAC`. One minor trade-off is the rigidity of phrase matching, but the use of token patterns for temperature thresholds (e.g., 1.5°C) successfully handled variations in formatting.