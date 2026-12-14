crea Multy editing  image con : (Qwen e flux2) edita imagini multiple, e animale con A2E 
Istalla Python 3.11: https://www.python.org/downloads/release/python-3110/
Istalla Anaconda: https://www.anaconda.com/download
istalla cursor: https://cursor.com/download
clona progetto: https://github.com/asprho-arkimete/Multy_editing_image_Qwen_flux2.git
crea ambiente virtuale: python -m venv vq
attiva ambiente: cd vq\Scripts, activate, cd.. cd..
scarica le lora: https://huggingface.co/Asprho/megalora/tree/main e mettile nella cartella: loraflux2
scarica le lora per qwen 2.1 file: lora qwen.txt e mettile nella cartella : lora_qwen
istalla cuda: pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu132
istalla requisiti: pip install -r requirements.txt
Avvia app per editing image : python qwen2.py
Avvia app per editing clips : python edit_video.py

