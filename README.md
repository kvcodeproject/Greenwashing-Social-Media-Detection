# Greenwashing Social Media Detection

Dr.Wenli HUANG - Principal Investigator

## Project Overview
This project aims to develop a framework for detecting greenwashing in social media content. Greenwashing is the practice of misleading consumers about environmental efforts of a company or organization. As more consumers are concerned about climate change and sustainability, it is crucial to identify when companies misrepresent their environmental actions.

ESG Category Scores:
•	Boolean data: Yes=1 (positive), No/Null=0; reversed for negative polarity. Defaults: 0 for most, 1 for specific (e.g., no operations in critical countries).
•	Numeric data: Only if reported; polarity determines if higher is better.
•	Industry-specific irrelevance marked N/R.
•	Percentile rank: (worse companies + (same/2)) / total with value. Benchmarked by TRBC industry for E/S/controversies, country for G.
Materiality Matrix:
•	Dynamic weights (1-10) based on industry impact, using proxies (e.g., CO2 emissions for Emission category).
•	Methods: Industry median for numeric (relative contribution to ESG universe); transparency % for Boolean.
•	Community fixed at 5 (equal importance). Governance based on data point count.
•	Normalized to 0-100%. Updated annually for active years.


## Documentation
- **Introduction:**  Overview of greenwashing and its implications in social media.
- **Methods:**  Detailed description of the methods used for detection, including data collection and analysis techniques.
- **Usage:**  Instructions on how to use the detection framework.
- **Contributing:**  Guidelines for contributing to the project.
- **License:**  Information about the project's licensing.

## Getting Started
To start using this project:
1. Clone the repository.
2. Install the required dependencies.
3. Run the detection scripts as per the documentation.

## Contact
For inquiries, please contact the project maintainers through GitHub issues or emails.

## Social Greenwashing Detection Index (SGDI)

SGDI (0-100) is a calibrated screening metric for potential greenwashing indicators in official corporate ESG social-media posts (Facebook, Instagram, LinkedIn, YouTube, WeChat, Weibo, Futu, Xueqiu). It is the average predicted probability (x100) that a blind coder labels a caption High, from logistic models trained on two coder label sets (310 stratified validation posts, sampling-weighted, L2-regularised). Bands: Low <30, Watch 30-50, Elevated 50-70, High >=70. Companion metrics: Vagueness (0-100), Specificity (0-100), EvidenceGap (=100-Specificity), and SymbolicLoad (share of symbolic claim forms: award/rating/report-only, vague superlative, future pledge without baseline, one-off event/philanthropy, partnership launch without outcome, green-finance label).

Cross-validated performance (5-fold): AUC 0.766 (Coder A), 0.732 (Coder B), 0.771 (consensus). SGDI is a triage/screening tool for prioritising full-post and report verification; it is not proof of greenwashing, intent, or prevalence.

### Transformer enhancement: FinBERT and ClimateBERT

- **FinBERT** (Araci, 2019, arXiv:1908.10063): BERT fine-tuned on financial text for financial sentiment. Planned feature: strongly positive FinBERT sentiment combined with low specificity indicates higher potential-greenwashing risk. Limitation: sentiment is not greenwashing; English financial-news training is weak for Chinese-language WeChat/Weibo posts without fine-tuning.
- **ClimateBERT** (Webersinke et al., 2022, arXiv:2110.12010): DistilRoBERTa fine-tuned on climate-related corporate text for climate sentiment, commitment/specificity, and TCFD-type classification. Planned features: climate relevance and commitment/specificity scores for environmental posts, ensembled with SGDI. Limitation: climate-only, English corporate-report training; commitment detection is not verification of truth.
- **SGDI v2 design:** dictionary indicators + vagueness/specificity + FinBERT sentiment + ClimateBERT climate/commitment scores as features in a logistic model trained on coder labels, with ablation tests for incremental AUC/precision/recall over SGDI v1 and calibration by platform and language. Human-coded validation remains required before substantive claims.
