#!/usr/bin/env bash
# One-time setup for SP-Acc / NLI-Acc (original LogicNLG checkpoints, 2020). Run from the repo root, in the
# existing venv. Safe to rerun: every step is skipped when already done.
set -e
cd "$(dirname "$0")/../external/LogicNLG"
pip install -q unidecode nltk
NLTK_ALLOW_PROXIED_URLOPEN=1 python - <<'E'
import nltk
for p in ["wordnet", "omw-1.4", "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng", "punkt", "punkt_tab", "stopwords"]:
    nltk.download(p, quiet=True)
print("nltk data ok")
E
for z in NLI_models parser_models; do
  if [ ! -d "$z" ]; then
    [ -f "$z.zip" ] || wget -q --show-progress "https://logicnlg.s3-us-west-2.amazonaws.com/$z.zip"
    unzip -q "$z.zip"
  fi
done
ls -la NLI_models parser_models
mkdir -p tmp/results
python - <<'E'
from transformers import BertModel, BertTokenizer
for m in ["bert-base-uncased", "bert-base-multilingual-uncased"]:
    BertTokenizer.from_pretrained(m); BertModel.from_pretrained(m)
print("bert models cached")
E
echo "SETUP OK"
