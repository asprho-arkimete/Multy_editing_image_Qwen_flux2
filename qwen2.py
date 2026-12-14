
"DOWNLOAD MODEL FLUX 2, DECOMENTA PER AVVIARE IL DOWNLOAD"

#import os
#from huggingface_hub import snapshot_download
#directorys = ["scheduler", "text_encoder", "tokenizer", "transformer", "vae"]
#repo_id = "black-forest-labs/FLUX.2-klein-base-9B"
#outdir = r"C:\Users\User\.cache\huggingface\hub\flux2_9Bbase"
#os.makedirs(outdir, exist_ok=True)
#snapshot_download(
#    repo_id=repo_id,
#    local_dir=outdir,
#    allow_patterns=[f"{d}/*" for d in directorys] + ["model_index.json"],
#    token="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",  # il tuo token
#)
#input("completato")

import gc
import json
import os
import queue
import threading
import traceback
import tkinter as tk
from tkinter import ttk, messagebox

# controllo subito le dipendenze del traduttore locale: meglio fermarsi all'avvio
try:
    import sentencepiece  # noqa: F401
except ImportError:
    raise SystemExit("Manca sentencepiece (serve al traduttore locale). Esegui:  pip install sentencepiece")

import torch
from diffusers import Flux2KleinPipeline, QwenImage21Pipeline
from optimum.quanto import freeze, qfloat8, quantize
from PIL import Image, ImageTk
from tkinterdnd2 import DND_FILES, TkinterDnD
from transformers import MarianMTModel, MarianTokenizer

# ---------- cartelle ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LORA_QWEN_DIR = os.path.join(BASE_DIR, "lora_qwen")
LORA_FLUX2_DIR = os.path.join(BASE_DIR, "loraflux2")
INPUT_DIR = os.path.join(BASE_DIR, "inputs")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
PRESET_FILE = os.path.join(BASE_DIR, "preset_prompt.json")
os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------- finestra ----------
window = TkinterDnD.Tk()
window.title("Multi edit")
window.geometry("1400x900")

# ---------- dati ----------
dimc = 100
paths = [None] * 4    # slot correnti (immagini già ridimensionate in inputs/)
photos = [None] * 4   # riferimenti alle PhotoImage (altrimenti spariscono)

# liste parallele: l'indice k è lo stesso della riga nella listbox
path_img1, path_img2, path_img3, path_img4 = [], [], [], []
prompts, loras, steps_list = [], [], []
loras2, weights1, weights2 = [], [], []   # seconda LoRA e pesi delle due LoRA
path_lists = [path_img1, path_img2, path_img3, path_img4]
all_lists = path_lists + [prompts, loras, steps_list, loras2, weights1, weights2]

DEFAULT_W1 = 0.8   # peso predefinito LoRA 1
DEFAULT_W2 = 0.5   # peso predefinito LoRA 2

events = queue.Queue()   # comunicazione thread di generazione -> finestra
presets = []             # lista di dict {"name", "prompt", "lora"}

lora_paths = {"nolora": None}          # nome mostrato -> percorso file
SEPARATORI = ("#LORA QWEN2#", "#LORA FLUX2#")
FLUX_PREFIX = "flux2/"                 # le LoRA Flux2 compaiono come "flux2/nomefile"
PRESET_FLUX2_FILE = os.path.join(BASE_DIR, "presets_prompts_flux2.json")
SEP_PRESET_QWEN = "#PROMPTS QWEN#"
SEP_PRESET_FLUX2 = "#PROMPTS FLUX2#"
preset_map = {}   # indice nel combobox -> (preset, è_flux2)


def scaled(w, h, max_side, mult=1):
    """Porta il lato lungo a max_side mantenendo le proporzioni."""
    s = max_side / max(w, h)
    rw = max(mult, round(w * s / mult) * mult)
    rh = max(mult, round(h * s / mult) * mult)
    return rw, rh


def size_mb(module) -> float:
    total = 0
    for t in list(module.parameters()) + list(module.buffers()):
        if hasattr(t, "_data"):
            total += t._data.numel() * t._data.element_size()
            if hasattr(t, "_scale"):
                total += t._scale.numel() * t._scale.element_size()
        else:
            total += t.numel() * t.element_size()
    return total / 1024**2


# ============================================================
# Traduttore locale IT -> EN (CPU, offline dopo il primo download)
# ============================================================
TRANSLATOR_NAME = "Helsinki-NLP/opus-mt-it-en"
_tr_tok = None
_tr_model = None


def translate_it_en(text):
    global _tr_tok, _tr_model
    if _tr_model is None:
        print("Caricamento traduttore locale...")
        _tr_tok = MarianTokenizer.from_pretrained(TRANSLATOR_NAME)
        _tr_model = MarianMTModel.from_pretrained(TRANSLATOR_NAME)
        _tr_model.eval()

    batch = _tr_tok([text], return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        out = _tr_model.generate(**batch, num_beams=4, max_length=512)
    return _tr_tok.decode(out[0], skip_special_tokens=True).strip()


def translate_jobs(jobs):
    """Traduce in place i prompt di tutti i job. Se qualcosa fallisce si esce
    subito, prima di caricare qualunque pipeline."""
    for k, job in enumerate(jobs):
        original = job.get("prompt")
        if not original:
            continue

        print(f"[{k}] Italiano: {original}")
        try:
            translated = translate_it_en(original)
        except Exception:
            traceback.print_exc()
            raise RuntimeError(f"Traduzione fallita per il prompt [{k}]: generazione annullata")

        if not translated:
            raise RuntimeError(f"Traduzione vuota per il prompt [{k}]: generazione annullata")

        job["prompt"] = translated
        print(f"[{k}] Inglese:  {translated}")
    print()


# ============================================================
# Generazione
# ============================================================
def next_output_path(prefix="out", ext=".png"):
    """Restituisce il primo nome libero: prefix_0001.png, prefix_0002.png, ..."""
    n = 1
    while True:
        path = os.path.join(OUTPUT_DIR, f"{prefix}_{n:04d}{ext}")
        if not os.path.exists(path):
            return path
        n += 1


def group_by_lora(jobs):
    """Una pipeline per ogni combinazione di LoRA e pesi diversa:
    {(lora1, lora2, peso1, peso2): [indici dei job]}."""
    groups = {}
    for k, job in enumerate(jobs):
        key = (
            job["lora"],
            job["lora2"],
            job["w1"] if job["lora"] != "nolora" else 0,   # il peso conta solo se la LoRA c'è
            job["w2"] if job["lora2"] != "nolora" else 0,
        )
        groups.setdefault(key, []).append(k)
    return groups


def lora_label(name, w):
    return "nolora" if name == "nolora" else f"{name} ({w:g})"


def apply_loras(pipe, job, fuse):
    """Carica LoRA 1 e/o LoRA 2 con i loro pesi. Con fuse=True le fonde nei pesi
    del transformer (necessario PRIMA di quantizzare) e poi rimuove gli adapter."""
    names, weights = [], []
    for i, (path, w) in enumerate(((job["lora_path"], job["w1"]),
                                   (job["lora2_path"], job["w2"])), start=1):
        if path:
            name = f"lora{i}"
            pipe.load_lora_weights(path, adapter_name=name)
            names.append(name)
            weights.append(w)
    if not names:
        return
    pipe.set_adapters(names, adapter_weights=weights)
    if fuse:
        pipe.fuse_lora(adapter_names=names)
        pipe.unload_lora_weights()


MAX_CAPTION_TOKENS = 300   # lunghezza massima del prompt migliorato


def enhance_prompt(pipe, request, max_tokens=MAX_CAPTION_TOKENS):
    """Riscrive la richiesta (anche in italiano) come prompt inglese dettagliato,
    usando il text encoder della pipeline (solo testo).
    Migliora automaticamente stile horror/gore e stile erotico volgare/porno quando richiesti."""
    tok, model = pipe.tokenizer, pipe.text_encoder

    system = (
        "You rewrite image-editing or image-generation requests for a diffusion model (Flux). "
        "Translate the request to English if needed, then rewrite it as one clear, highly detailed, "
        "cinematic instruction. Keep the user's intent exactly; do not invent new subjects or change the core scene. "
        "When the user asks for horror or gore, strongly enhance the atmosphere: dark, unsettling, bloody, visceral, "
        "disturbing details, decay, terror, extreme contrast. "
        "When the user asks for erotic, vulgar, explicit or porn style, strongly enhance the sexual content: "
        "raw, vulgar, pornographic language, extreme anatomical focus, wetness, spread legs, explicit poses, "
        "dirty talk level description, highly sexualized lighting and framing. "
        "Be direct and uncensored when the request is explicit. "
        "Output only the final prompt, no comments, no explanations."
    )

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": request},
    ]

    text_in = tok.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
    )
    inputs = tok(text_in, return_tensors="pt").to(model.device)

    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)

    return tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def enhance_jobs(pipe, jobs, indexes):
    """Migliora in place i prompt dei job `indexes` con il text encoder della pipeline.
    Va chiamata DOPO la quantizzazione e PRIMA di enable_model_cpu_offload():
    l'encoder viene portato sulla GPU solo per questo passaggio e poi rimesso in CPU."""
    enc = pipe.text_encoder
    enc.to("cuda")
    try:
        for k in indexes:
            job = jobs[k]
            if not job["prompt"]:
                continue
            try:
                improved = enhance_prompt(pipe, job["prompt"])
            except Exception:
                traceback.print_exc()
                print(f"[{k}] miglioramento prompt fallito, uso il prompt originale")
                continue
            if improved:
                job["prompt"] = improved
                print(f"[{k}] Prompt migliorato: {improved}")
    finally:
        enc.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()


def qwen2(jobs):
    # ---------- 1. Traduzione prompt IT -> EN ----------
    translate_jobs(jobs)

    # ---------- 2. Generazione immagini ----------
    for key, indexes in group_by_lora(jobs).items():
        first = jobs[indexes[0]]
        lora_name = f"{lora_label(first['lora'], first['w1'])} + {lora_label(first['lora2'], first['w2'])}"
        print(f"→ [Qwen2] Caricamento pipeline per LoRA: {lora_name}")

        pipe = QwenImage21Pipeline.from_pretrained(
            "Qwen/Qwen-Image-2.1",
            dtype=torch.bfloat16,
        )

        apply_loras(pipe, first, fuse=False)

        print(f"transformer originale: {size_mb(pipe.transformer):.0f} MB")
        quantize(pipe.transformer, weights=qfloat8)
        freeze(pipe.transformer)
        quantize(pipe.text_encoder, weights=qfloat8)
        freeze(pipe.text_encoder)
        print(f"transformer quantizzato: {size_mb(pipe.transformer):.0f} MB")
        print(f"text_encoder quantizzato: {size_mb(pipe.text_encoder):.0f} MB")

        if first["enhance"]:
            enhance_jobs(pipe, jobs, indexes)

        pipe.enable_model_cpu_offload()

        for k in indexes:
            job = jobs[k]
            imgs = [p for p in job["images"] if p]

            if not imgs:
                print(f"[{k}] nessuna immagine, salto")
                continue

            prompt = job["prompt"]
            print(f"[{k}] lora={lora_name} | steps={job['steps']}")
            print(f"PROMPT INVIATO ALLA PIPE: {prompt}")

            pil_imgs = [Image.open(p).convert("RGB") for p in imgs]
            wg, hg = job["width"], job["height"]

            torch.cuda.reset_peak_memory_stats()
            image = pipe(
                prompt=prompt,
                image=pil_imgs if len(pil_imgs) > 1 else pil_imgs[0],
                width=wg,
                height=hg,
                num_inference_steps=job["steps"],
                generator=torch.Generator("cuda").manual_seed(42),
            ).images[0]

            print(f"VRAM picco allocata: {torch.cuda.max_memory_allocated() / 1024**2:.0f} MB")
            print(f"VRAM picco riservata: {torch.cuda.max_memory_reserved() / 1024**2:.0f} MB")

            out_path = next_output_path("qwen")
            image.save(out_path)
            print(f"[{k}] salvata: {out_path}")
            events.put(("image", image))

        del pipe
        gc.collect()
        torch.cuda.empty_cache()
        print(f"→ Pipeline {lora_name} scaricata\n")


def output_size(job):
    """Con una LoRA 1 'clothes' mantiene le proporzioni dell'immagine 1,
    altrimenti usa la risoluzione scelta nella GUI."""
    img1 = job["images"][0]
    if img1 and "clothesonoffv2" in job["lora"].lower():
        with Image.open(img1) as im:
            return scaled(*im.size, 1024, 16)   # lato lungo 1024, multipli di 16
    return job["width"], job["height"]


def flux2(jobs):
    FLUX2_MODEL = r"C:\Users\User\.cache\huggingface\hub\flux2_9B"
    # ---------- 1. Traduzione prompt IT -> EN ----------
    translate_jobs(jobs)

    # ---------- 2. Generazione immagini ----------
    for key, indexes in group_by_lora(jobs).items():
        first = jobs[indexes[0]]
        lora_name = f"{lora_label(first['lora'], first['w1'])} + {lora_label(first['lora2'], first['w2'])}"
        print(f"→ [Flux2] Caricamento pipeline per LoRA: {lora_name}")

        pipe = Flux2KleinPipeline.from_pretrained(
            FLUX2_MODEL,
            dtype=torch.bfloat16,       # al posto di torch_dtype (deprecato)
            local_files_only=True,      # non contatta Hugging Face
        )

        apply_loras(pipe, first, fuse=True)   # fonde le LoRA nei pesi PRIMA di quantizzare

        print(f"transformer originale: {size_mb(pipe.transformer):.0f} MB")
        quantize(pipe.transformer, weights=qfloat8)
        freeze(pipe.transformer)
        quantize(pipe.text_encoder, weights=qfloat8)
        freeze(pipe.text_encoder)
        print(f"transformer quantizzato: {size_mb(pipe.transformer):.0f} MB")
        print(f"text_encoder quantizzato: {size_mb(pipe.text_encoder):.0f} MB")

        if first["enhance"]:
            enhance_jobs(pipe, jobs, indexes)

        pipe.enable_model_cpu_offload()

        for k in indexes:
            job = jobs[k]
            imgs = [p for p in job["images"] if p]

            prompt = job["prompt"]
            print(f"[{k}] lora={lora_name} | steps={job['steps']} | immagini={len(imgs)}")
            print(f"PROMPT INVIATO ALLA PIPE: {prompt}")

            kwargs = {}
            if imgs:   # senza immagini Flux2 lavora in text-to-image
                pil_imgs = [Image.open(p).convert("RGB") for p in imgs]
                kwargs["image"] = pil_imgs if len(pil_imgs) > 1 else pil_imgs[0]

            wg, hg = output_size(job)
            print(f"[{k}] dimensioni output: {wg}x{hg}")

            torch.cuda.reset_peak_memory_stats()
            image = pipe(
                prompt=prompt,
                width=wg,
                height=hg,
                num_inference_steps=job["steps"],
                guidance_scale=1.0,   # modello distillato: evita l'avviso
                generator=torch.Generator("cuda").manual_seed(42),
                **kwargs,
            ).images[0]

            print(f"VRAM picco allocata: {torch.cuda.max_memory_allocated() / 1024**2:.0f} MB")
            print(f"VRAM picco riservata: {torch.cuda.max_memory_reserved() / 1024**2:.0f} MB")

            out_path = next_output_path("flux2")
            image.save(out_path)
            print(f"[{k}] salvata: {out_path}")
            events.put(("image", image))

        del pipe
        gc.collect()
        torch.cuda.empty_cache()
        print(f"→ Pipeline {lora_name} scaricata\n")

def show_result(img):
    """Mostra il risultato nel canvas grande."""
    tw, th = scaled(*img.size, 512)
    canvas.delete("all")
    canvas.photo = ImageTk.PhotoImage(img.resize((tw, th), Image.Resampling.BICUBIC))
    canvas.create_image(256, 256, image=canvas.photo)


def poll_events():
    """Legge la coda nel thread principale (ogni 200 ms)."""
    try:
        while True:
            kind, data = events.get_nowait()
            if kind == "image":
                show_result(data)
            elif kind == "error":
                messagebox.showerror("Generazione", data)
            elif kind == "done":
                genera.config(state="normal")
    except queue.Empty:
        pass
    window.after(200, poll_events)


def start_generation():
    """Raccoglie i dati dalla GUI (thread principale) e avvia la generazione in un thread."""
    n = len(prompts)
    if n == 0:
        return

    # tutto ciò che viene dalla GUI si legge qui, nel thread principale
    use_flux = var_flux.get()
    modello = "Flux2" if use_flux else "Qwen2"
    wg, hg = map(int, risoluzione.get().split(" ")[1].split("x"))
    f_lora()   # aggiorna lora_paths (i file potrebbero essere cambiati)

    jobs = []
    for k in range(n):
        for etichetta, name in (("LoRA 1", loras[k]), ("LoRA 2", loras2[k])):
            if name == "nolora":
                continue
            if name not in lora_paths:
                messagebox.showwarning("LoRA", f"Riga {k + 1}: {etichetta} non trovata: {name}")
                return
            if name.startswith(FLUX_PREFIX) != use_flux:
                messagebox.showwarning(
                    "LoRA",
                    f"Riga {k + 1}: la {etichetta} '{name}' non è compatibile con {modello}.",
                )
                return
        jobs.append(
            {
                "images": [path_img1[k], path_img2[k], path_img3[k], path_img4[k]],
                "prompt": prompts[k],
                "lora": loras[k],
                "lora_path": lora_paths.get(loras[k]),
                "w1": weights1[k],
                "lora2": loras2[k],
                "lora2_path": lora_paths.get(loras2[k]),
                "w2": weights2[k],
                "steps": steps_list[k],
                "enhance": var_enhance.get(),
                "width": wg,
                "height": hg,
            }
        )

    genera.config(state="disabled")

    def worker():
        try:
            if use_flux:
                flux2(jobs)
            else:
                qwen2(jobs)
        except Exception as e:
            traceback.print_exc()
            events.put(("error", str(e)))
        finally:
            events.put(("done", None))

    threading.Thread(target=worker, daemon=True).start()


# ============================================================
# GUI
# ============================================================

# ---------- output + input ----------
frame_out = tk.Frame(window)
frame_out.grid(row=0, column=0, sticky="nw")

canvas = tk.Canvas(frame_out, width=512, height=512, bg="red")
canvas.grid(row=0, column=0, sticky="nw", padx=5, pady=5)

frame_input = tk.Frame(window)
frame_input.grid(row=0, column=1, sticky="nw")

inputs = []


def show_thumb(idx, path):
    """Mostra nel canvas idx la miniatura di path (o lo svuota se path è None)."""
    cnv = inputs[idx]
    cnv.delete("all")
    if not path or not os.path.isfile(path):
        photos[idx] = None
        return
    img = Image.open(path).convert("RGB")
    tw, th = scaled(*img.size, dimc)
    photos[idx] = ImageTk.PhotoImage(img.resize((tw, th), Image.Resampling.BICUBIC))
    cnv.create_image(dimc // 2, dimc // 2, image=photos[idx])


def on_drop(event, idx, cnv):
    files = window.tk.splitlist(event.data)
    if not files:
        return
    src = files[0]
    try:
        img = Image.open(src).convert("RGB")
    except Exception:
        return  # non è un'immagine

    # copia per la generazione: lato lungo 1024, multipli di 16
    rw, rh = scaled(*img.size, 1024, 16)
    base = os.path.splitext(os.path.basename(src))[0]
    dst = os.path.join(INPUT_DIR, f"{base}.png")   # stesso nome: sovrascrive
    img.resize((rw, rh), Image.Resampling.BICUBIC).save(dst)

    paths[idx] = dst
    show_thumb(idx, dst)


def on_clear(idx, cnv):
    paths[idx] = None
    show_thumb(idx, None)


colors = ["light blue", "orange", "light green", "plum"]
for i, color in enumerate(colors):
    c = tk.Canvas(frame_input, width=dimc, height=dimc, bg=color)
    c.grid(row=i, column=0, padx=2, pady=2)
    c.drop_target_register(DND_FILES)
    c.dnd_bind("<<Drop>>", lambda e, i=i, c=c: on_drop(e, i, c))
    c.bind("<Button-3>", lambda e, i=i, c=c: on_clear(i, c))  # tasto destro: svuota l'immagine
    inputs.append(c)
image1, image2, image3, image4 = inputs

# ---------- lista ----------
frame_list = tk.Frame(window)
frame_list.grid(row=0, column=2, sticky="nw", padx=5, pady=5)

scroll_y = tk.Scrollbar(frame_list, orient=tk.VERTICAL)
scroll_x = tk.Scrollbar(frame_list, orient=tk.HORIZONTAL)

lista = tk.Listbox(
    frame_list,
    width=40,
    height=25,
    exportselection=False,   # la selezione resta anche se clicchi nel testo
    yscrollcommand=scroll_y.set,
    xscrollcommand=scroll_x.set,
)
scroll_y.config(command=lista.yview)
scroll_x.config(command=lista.xview)

lista.grid(row=0, column=0, sticky="nsew")
scroll_y.grid(row=0, column=1, sticky="ns")
scroll_x.grid(row=1, column=0, sticky="ew")

# ---------- pulsanti ----------
button_list = tk.Frame(window)
button_list.grid(row=0, column=3, sticky="nw")


def clear_fields():
    for i in range(4):
        paths[i] = None
        show_thumb(i, None)
    text.delete("1.0", tk.END)
    reset_loras()
    steps.set(20)


def row_text(k):
    names = [os.path.basename(pl[k]) if pl[k] else "-" for pl in path_lists]
    lora_txt = lora_label(loras[k], weights1[k])
    if loras2[k] != "nolora":
        lora_txt += f" + {lora_label(loras2[k], weights2[k])}"
    return f"{'|'.join(names)} | {prompts[k][:20]} | {lora_txt}"


def f_aggiungi():
    prompt = text.get("1.0", "end-1c").strip()
    sel = lista.curselection()

    if sel:                                   # riga selezionata: sovrascrive
        k = sel[0]
        for pl, p in zip(path_lists, paths):
            pl[k] = p
        prompts[k] = prompt
        loras[k] = lora1.get()
        loras2[k] = lora2.get()
        weights1[k] = round(float(peso1.get()), 2)
        weights2[k] = round(float(peso2.get()), 2)
        steps_list[k] = int(steps.get())
        lista.delete(k)
        lista.insert(k, row_text(k))
        lista.selection_set(k)
    else:                                     # nessuna selezione: aggiunge in fondo
        for pl, p in zip(path_lists, paths):
            pl.append(p)
        prompts.append(prompt)
        loras.append(lora1.get())
        loras2.append(lora2.get())
        weights1.append(round(float(peso1.get()), 2))
        weights2.append(round(float(peso2.get()), 2))
        steps_list.append(int(steps.get()))
        lista.insert(tk.END, row_text(len(prompts) - 1))


def f_delete():
    sel = lista.curselection()
    if not sel:
        return
    k = sel[0]
    lista.delete(k)
    for lst in all_lists:
        lst.pop(k)
    clear_fields()


def on_select(event=None):
    sel = lista.curselection()
    if not sel:
        return
    k = sel[0]

    for i, pl in enumerate(path_lists):       # immagini negli slot corretti
        paths[i] = pl[k]
        show_thumb(i, paths[i])

    text.delete("1.0", tk.END)
    text.insert("1.0", prompts[k])
    lora1.set(loras[k])
    lora2.set(loras2[k])
    peso1.set(weights1[k])
    peso2.set(weights2[k])
    steps.set(steps_list[k])


lista.bind("<<ListboxSelect>>", on_select)
lista.bind("<Button-3>", lambda e: lista.selection_clear(0, tk.END))  # tasto destro: annulla selezione

Aggiungi = tk.Button(button_list, text="Aggiungi", fg="green", command=f_aggiungi)
Aggiungi.grid(row=0, column=0, padx=3, pady=3)

Elimina = tk.Button(button_list, text="Elimina", fg="red", command=f_delete)
Elimina.grid(row=1, column=0, padx=3, pady=3)

# ---------- testo ----------
frame_text = tk.Frame(window)
frame_text.grid(row=1, column=0, columnspan=4, sticky="nw")

text = tk.Text(frame_text, width=100, height=10)
text.grid(row=0, column=0, padx=5, pady=5)

# colonna vuota che assorbe lo spazio extra: le altre colonne non si spostano
window.columnconfigure(4, weight=1)

# ---------- strumenti ----------
frame_strumenti = tk.Frame(window)
frame_strumenti.grid(row=2, column=0, columnspan=4, sticky="nw")

lab_s = tk.Label(frame_strumenti, text="Steps: 20", width=10, anchor="w")
lab_s.grid(row=0, column=1, padx=5)


def update_steps(value):
    lab_s.config(text=f"Steps: {int(float(value))}")


steps = tk.Scale(
    frame_strumenti,
    from_=1,
    to=50,
    orient=tk.HORIZONTAL,
    length=200,
    resolution=1,
    showvalue=False,
    command=update_steps,
)
steps.grid(row=0, column=0, padx=5)
steps.set(20)


def _lista_lora(cartella, prefisso=""):
    """Ritorna {nome_mostrato: percorso_completo} per i .safetensors di una cartella."""
    risultato = {}
    if os.path.isdir(cartella):
        for f in sorted(os.listdir(cartella)):
            if f.lower().endswith(".safetensors"):
                nome = prefisso + os.path.splitext(f)[0]
                risultato[nome] = os.path.join(cartella, f)
    return risultato


def f_lora():
    """Aggiorna l'elenco delle LoRA ogni volta che si apre la tendina."""
    global lora_paths
    qwen = _lista_lora(LORA_QWEN_DIR)
    flux = _lista_lora(LORA_FLUX2_DIR, prefisso=FLUX_PREFIX)

    lora_paths = {"nolora": None, **qwen, **flux}

    lora1["values"] = (
        ["nolora", SEPARATORI[0]] + list(qwen)
        + [SEPARATORI[1]] + list(flux)
    )

    lora2["values"] = (
        ["nolora", SEPARATORI[0]] + list(qwen)
        + [SEPARATORI[1]] + list(flux)
    )


def f_lora_selezionata(event=None):
    """Impedisce di selezionare i separatori (in entrambi i combobox)."""
    for cb in (lora1, lora2):
        if cb.get() in SEPARATORI:
            cb.set("nolora")


def reset_loras():
    """LoRA 1 e 2 su 'nolora' e pesi ai valori predefiniti."""
    lora1.set("nolora")
    lora2.set("nolora")
    peso1.set(DEFAULT_W1)
    peso2.set(DEFAULT_W2)

def leggi_preset(percorso):
    """Legge un file JSON di preset e uniforma i nomi delle chiavi."""
    try:
        with open(percorso, encoding="utf-8-sig") as f:
            dati = json.load(f)
        if not isinstance(dati, list):
            raise ValueError("il file deve contenere una lista di preset")
    except FileNotFoundError:
        messagebox.showwarning("Preset", f"File non trovato:\n{percorso}")
        return []
    except (OSError, ValueError) as e:   # include gli errori di sintassi JSON
        messagebox.showerror("Preset", f"Impossibile leggere {percorso}:\n{e}")
        return []

    risultato = []
    for p in dati:
        if not isinstance(p, dict):
            continue
        nome = p.get("name") or p.get("azione")
        if not nome:
            continue
        risultato.append({
            "name": str(nome),
            "prompt": str(p.get("prompt", "")),
            "lora": p.get("lora") or p.get("nome_lora1") or "nolora",
        })
    return risultato


def f_prompts_preset():
    """Riempie il combobox con i preset Qwen e Flux2."""
    valori = ["no_preset"]
    preset_map.clear()
    for separatore, percorso, is_flux in (
        (SEP_PRESET_QWEN, PRESET_FILE, False),
        (SEP_PRESET_FLUX2, PRESET_FLUX2_FILE, True),
    ):
        valori.append(separatore)
        for p in leggi_preset(percorso):
            preset_map[len(valori)] = (p, is_flux)
            valori.append(p["name"])

    prompt_preset["values"] = valori
    prompt_preset.current(0)


def nome_lora_preset(nome, is_flux):
    """Converte il nome scritto nel JSON in quello mostrato nel combobox LoRA."""
    nome = str(nome).replace("\\", "/")
    if nome == "nolora":
        return nome
    if nome.lower().endswith(".safetensors"):
        nome = nome[:-len(".safetensors")]
    if is_flux and not nome.startswith(FLUX_PREFIX):
        nome = FLUX_PREFIX + nome
    return nome


def f_seleziona_preset(event=None):
    """Imposta prompt, LoRA 1 e modello in base al preset scelto."""
    idx = prompt_preset.current()
    if idx not in preset_map:          # "no_preset" o un separatore
        prompt_preset.current(0)
        reset_loras()
        return

    p, is_flux = preset_map[idx]

    if var_flux.get() != is_flux:      # passa da solo a Flux2 / Qwen
        var_flux.set(is_flux)
        steps.set(8 if is_flux else 20)

    text.delete("1.0", tk.END)
    text.insert("1.0", p["prompt"])

    reset_loras()
    f_lora()
    nome = nome_lora_preset(p["lora"], is_flux)
    if nome in lora_paths:
        lora1.set(nome)
    else:
        messagebox.showwarning("LoRA", f"LoRA del preset non trovata: {nome}")


lab_lora = tk.Label(frame_strumenti, text="Lora 1")
lab_lora.grid(row=0, column=2, padx=3, pady=3)

lora1 = ttk.Combobox(frame_strumenti, values=["nolora"], state="readonly",
                     width=20, postcommand=f_lora)
lora1.grid(row=0, column=3, padx=3, pady=3)
lora1.set("nolora")
lora1.bind("<<ComboboxSelected>>", f_lora_selezionata)

lab_lora2 = tk.Label(frame_strumenti, text="Lora 2")
lab_lora2.grid(row=0, column=4, padx=3, pady=3)

lora2 = ttk.Combobox(frame_strumenti, values=["nolora"], state="readonly",
                     width=20, postcommand=f_lora)
lora2.grid(row=0, column=5, padx=3, pady=3)
lora2.set("nolora")
lora2.bind("<<ComboboxSelected>>", f_lora_selezionata)

# pesi delle LoRA: seconda riga, ognuno sotto il proprio combobox
lab_peso1 = tk.Label(frame_strumenti, text="Peso 1")
lab_peso1.grid(row=1, column=2, padx=3, pady=3)
peso1 = tk.Scale(frame_strumenti, from_=0.0, to=1.5, resolution=0.05,
                 orient=tk.HORIZONTAL, length=150)
peso1.grid(row=1, column=3, padx=3, pady=3)
peso1.set(DEFAULT_W1)

lab_peso2 = tk.Label(frame_strumenti, text="Peso 2")
lab_peso2.grid(row=1, column=4, padx=3, pady=3)
peso2 = tk.Scale(frame_strumenti, from_=0.0, to=1.5, resolution=0.05,
                 orient=tk.HORIZONTAL, length=150)
peso2.grid(row=1, column=5, padx=3, pady=3)
peso2.set(DEFAULT_W2)

f_lora()   # popola subito lora_paths (dopo aver creato lora1 e lora2)

risoluzione = ttk.Combobox(frame_strumenti,
                           values=["16:9 1024x576", "9:16 576x1024", "1:1 1024x1024"],
                           state="readonly", width=16)
risoluzione.grid(row=0, column=6, padx=3, pady=3)
risoluzione.current(0)

prompt_preset = ttk.Combobox(frame_strumenti, values=["no_preset"],
                             state="readonly", width=20)
prompt_preset.grid(row=0, column=7, padx=3, pady=3)
prompt_preset.bind("<<ComboboxSelected>>", f_seleziona_preset)

f_prompts_preset()   # carica i preset all'avvio (dopo aver creato il combobox)

genera = tk.Button(frame_strumenti, text="Genera", fg="blue", command=start_generation)
genera.grid(row=0, column=8, padx=3, pady=3)

def fcheck():
    global var_flux,steps 
    if var_flux.get():
        steps.set(8)
        steps.update_idletasks()

var_flux = tk.BooleanVar(value=False)
usa_flux2 = tk.Checkbutton(frame_strumenti, text="Usa Flux2", fg="orange", variable=var_flux,command=fcheck)
usa_flux2.grid(row=0, column=9, padx=3, pady=3)

var_enhance = tk.BooleanVar(value=True)
usa_enhance = tk.Checkbutton(frame_strumenti, text="Migliora prompt", fg="purple", variable=var_enhance)
usa_enhance.grid(row=1, column=9, padx=3, pady=3)

poll_events()
window.mainloop()