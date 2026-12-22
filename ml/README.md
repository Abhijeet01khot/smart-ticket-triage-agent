# Offline ticket classifiers

Streamlit uses these classifiers in **Local ML** mode. They predict six categories and P0, P1 or P2. Each saved prediction requires human review. Both the app and the command-line preview preserve any rule-based P0. The preview does not save a ticket. Training and prediction require no Gemini key or calls.

## Hosted models

The Streamlit demo loads the two data-only gzip JSON files in `ml/bundled/`. They contain TF-IDF feature vocabulary, IDF weights, linear SVM coefficients, biases and labels. Their training sources are the public BANKING77 and Bitext inputs and the bundled synthetic scenarios described below. The helpdesk data is used for evaluation only. Local development prefers a complete pair of trusted joblib files under `models/` when present.

To rebuild the public bundles after installing the training dependencies and fetching inputs, run `python -m ml.package`. This command trains from the verified inputs without importing private review sheets or local joblib models. It checks every prepared message against the scikit-learn predictions before replacing either file. Keep private tickets and corrections outside the public scenario file.

## Retrain on Windows

From the project root in PowerShell, use the project's virtual environment. Install the existing app requirements for the rule comparison and the separate ML requirements for training. The first fetch needs internet access if the verified files are missing. Existing verified copies are reused.

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-ml.txt
.\venv\Scripts\python.exe -m ml.fetch
.\venv\Scripts\python.exe -m ml.train
.\venv\Scripts\python.exe -m ml.predict "I paid yesterday and my order is still missing"
.\venv\Scripts\python.exe -m unittest ml.test_pipeline
```

Use `python -m ml.fetch --verify-only` for a fully offline input check. The downloader refuses changed files. Check the source and license before updating file hashes. Use only local joblib artifacts you trained yourself because loading a serialized model can run code.

Training replaces `models/category.joblib`, `models/priority.joblib`, `data/processed/cases.jsonl`, `reports/local/results.md` and `reports/local/metrics.json`. Keep these outputs local. The saved estimators include training vocabulary and the processed cases contain message text. The report includes counts, accuracy, macro and weighted F1, per-class precision, recall and confusion matrices. The ten bundled demo messages are reserved for manual smoke tests.

## Inputs and decisions

| Source and attribution | Use |
|---|---|
| [BANKING77, PolyAI, Casanueva et al.](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Map 30 of 77 intents to project categories. Keep the original test split. Reserve about one fifth of eligible training texts for validation by stable text hash. Card malfunctions are an imperfect proxy for technical issues. |
| [Bitext customer support dataset, v11](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) · [CDLA Sharing 1.0](https://cdla.dev/sharing-1-0/) | Synthetic customer instructions only. Map 23 intents. Use up to 100 distinct normalized messages per intent, sampled by hash, for category training only. Ignore responses, flags and unused intents. |
| [Mohammad Abdellatif, Help Desk Tickets, version 2](https://doi.org/10.17632/btm76zndnt.2) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | External priority check only. Reassemble nonprivate reporter utterances in comment zero at creation time. Require at least four normalized words. Exclude later comments and workflow information. Treat Blocker as P0, Highest and High as P1, Medium and lower as P2. This provisional mapping may differ from the originating team's policy. |
| `ml/scenarios.tsv` | 142 AI-authored pairs with provisional labels, including 111 training pairs, 14 validation pairs and 17 test pairs. Both messages in a pair share one split. These supply priority training labels until additional reviewed tickets are provided. |

Normalization removes placeholders, links, emails, long numeric strings and punctuation, folds case and normalizes spacing. This is partial cleanup. Remove confidential details manually before using any real cases. Duplicate normalized messages are removed across sources, favoring held-out examples. Related wording may still occur across datasets. The original source labels, project mappings and group identifiers are separate from model features. See `ml/data.py` for the full mappings.

Both models use word and character TF-IDF fitted only on training text. Logistic regression, linear SVM and multinomial Naive Bayes share the same features within each task. Category selection averages validation macro F1 equally across sources, breaking ties on combined macro F1. Priority selection uses P0 recall then macro F1. Exact ties keep the first candidate. Evaluation uses the chosen training fit without refitting on validation. Reported metrics measure raw predictions, before any P0 rule. No calibrated confidence is claimed.

The banking test dominates overall category accuracy. Check the scenario rows separately. The external priority results measure transfer across support domains with different label definitions. Use independently reviewed in-domain tickets before making a deployment decision.

## Review and retrain

1. Run `.\venv\Scripts\python.exe -m ml.review` to create `data/reviews/scenarios.csv` if missing. The command appends missing scenarios and preserves existing reviews.
2. Check the proposed category and priority. Set `reviewed` to `true` only for rows you approved or corrected. Preserve the scenario text, group and split. The baseline still uses provisional scenarios. Unapproved spreadsheet edits are ignored.
3. For additional de-identified tickets use the same columns. Give related messages one stable group ID and split. Reserve IDs beginning with `pair-` for bundled scenarios. Allowed splits are `train`, `validation` and `test`. Keep an independent test set untouched during tuning.
4. Run `.\venv\Scripts\python.exe -m ml.train --reviews data/reviews/scenarios.csv`. Approved corrections replace the matching proposal in its original split. New reviewed scenarios and reviewed real tickets are identified separately in the report.

Use `account`, `billing`, `delivery`, `general`, `refund` or `technical`. Use P0 for critical incidents including compromise or total outage, P1 for blocked access, payment failures and delays, and P2 for routine questions or updates.
