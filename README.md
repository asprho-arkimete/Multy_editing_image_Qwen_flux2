# Multi Editing Image: Qwen-Image 2.1 e FLUX.2 Klein

App desktop (Tkinter) per modificare in locale più immagini con **Qwen-Image 2.1** o **FLUX.2 Klein 9B**, con un editor per montare le clip animate con **A2E**.

## Funzioni

**Editing immagini (`qwen2.py`)**
- Fino a 4 immagini di riferimento per ogni lavoro, con trascinamento
- Coda di lavori, ognuno con prompt, step e fino a 2 LoRA con peso regolabile
- Prompt in italiano, tradotti in locale in inglese
- Miglioramento automatico del prompt (opzione **Migliora prompt**)
- Formati 16:9, 9:16 e 1:1

**Editing clip (`edit_video.py`)**
- Apertura di [A2E image-to-video](https://video.a2e.ai/image-to-video) in Microsoft Edge
- Timeline per unire le clip, estrarre fotogrammi, tagliare e aggiungere l'audio

## Requisiti

- Windows 10 o 11
- GPU NVIDIA con driver aggiornati
- Diverse decine di GB liberi su disco per i modelli
- [Python 3.12](https://www.python.org/downloads/windows/) (le dipendenze non si installano con la 3.11)
- [Git](https://git-scm.com/downloads)
- Microsoft Edge (per il pulsante A2E)
- Facoltativo: un editor come [Cursor](https://cursor.com/download)

Anaconda non serve: il progetto usa `venv`.

## Installazione

Da un terminale (Prompt dei comandi):

```bat
git clone https://github.com/asprho-arkimete/Multy_editing_image_Qwen_flux2.git
cd Multy_editing_image_Qwen_flux2

py -3.12 -m venv vq
vq\Scripts\activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` include già PyTorch con CUDA (`cu132`), quindi non serve installarlo a parte.

## Modelli

### FLUX.2 Klein 9B

1. Accetta la licenza nella [pagina del modello](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B).
2. Accedi a Hugging Face con un tuo token (non scriverlo mai nel codice):

```bat
hf auth login
```

3. Scarica il modello nella cartella usata dall'app:

```bat
hf download black-forest-labs/FLUX.2-klein-9B --include "scheduler/*" "text_encoder/*" "tokenizer/*" "transformer/*" "vae/*" "model_index.json" --local-dir "%USERPROFILE%\.cache\huggingface\hub\flux2_9B"
```

4. In `qwen2.py`, dentro la funzione `flux2`, controlla che `FLUX2_MODEL` punti a quella cartella. Il percorso predefinito usa l'utente `User`.

### Qwen-Image 2.1 e traduttore

Vengono scaricati automaticamente al primo utilizzo.

### LoRA 
scarica le lora flux 2: https://huggingface.co/Asprho/megalora/tree/main e mettile nella cartella:'loraflux2'
scarica le lora qwen 2.1 del file: 'lora qwen.txt' e mettile nella cartella: 'lora_qwen'

Metti i file `.safetensors` nella cartella adatta, creandola se manca:

| Modello | Cartella |
|---|---|
| Qwen-Image 2.1 | `lora_qwen` |
| FLUX.2 Klein | `loraflux2` |

Usa solo LoRA compatibili con il modello e rispetta la loro licenza.

## Avvio

Con l'ambiente virtuale attivo:

```bat
python qwen2.py
python edit_video.py
```

## Come si usa

### Immagini

1. Trascina fino a 4 immagini nei riquadri colorati (tasto destro per svuotarne uno).
2. Scrivi il prompt e scegli LoRA, step e formato.
3. Premi **Aggiungi** per mettere il lavoro in coda.
4. Per usare FLUX.2 attiva **Usa Flux2** (imposta 8 step).
5. Premi **Genera**. I risultati vengono salvati in `outputs/`.

Per modificare un lavoro selezionalo, cambia i valori e premi **Aggiungi**. Il tasto destro sulla lista annulla la selezione.

### Preset (facoltativi)

L'app cerca `preset_prompt.json` (Qwen) e `presets_prompts_flux2.json` (FLUX.2). Se mancano, all'avvio compare un avviso. Formato:

```json
[
  { "name": "Tramonto", "prompt": "cambia il cielo in un tramonto", "lora": "nolora" }
]
```

### Video

1. Premi **A2E** e genera l'animazione sul sito (servizio esterno: le immagini che carichi escono dal tuo PC).
2. Scarica la clip.
3. Premi **Aggiungi** e trascina la clip nel riquadro.
4. Se vuoi, usa **Apri File Audio** e **Taglia inizio Audio**.
5. Premi **Rendering**: il file viene salvato come `video_completo1.mp4`.

## Uso responsabile

- Usa foto di persone reali solo con il loro consenso.
- È vietato creare immagini o video sessuali o di nudo di persone reali senza consenso.
- È vietato qualsiasi contenuto sessuale che coinvolga minori.
- Rispetta le leggi del tuo Paese e le licenze di modelli, LoRA e servizi.

