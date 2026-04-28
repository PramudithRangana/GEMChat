@echo off
echo Starting Raw text Cleaning...

set RAW="DATA/processed/*.txt"
set TOK="DATA/tokenized/tokenizer.json"
set IDS="DATA/tokenized/token_ids

:: Tokenize all Prepared text in DATA/tokenized
python -m Txt_Tokenizer.prepare_data --raw_glob %RAW% --out_tokenizer %TOK% --out_ids %IDS%
pause