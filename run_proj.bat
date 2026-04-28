@echo off
echo Starting GEMChat Pipeline...
:: 1. Download Q&A Data
python -m Web_Scraping_for_TXT.QA_DatasetDownloader

:: 2. Scrape Web Data
python -m Web_Scraping_for_TXT.ModelTrainer_Downloader

:: 3. Clean all text in DATA/raw
python -m txt_Cleaning.txt_processor

:: 4. Tokenize for training
python -m Txt_Tokenizer.prepare_data

:: 5. Train the model
python -m Train_to_model.model_Trainer

:: 6. Run Assistant
python -m Text_Generator.MiniGEMAssistant

pause
