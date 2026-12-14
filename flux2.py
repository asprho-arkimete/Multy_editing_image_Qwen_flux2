import os
from huggingface_hub import snapshot_download

directorys = ["scheduler", "text_encoder", "tokenizer", "transformer", "vae"]

repo_id = "black-forest-labs/FLUX.2-klein-9B"
outdir = r"C:\Users\User\.cache\huggingface\hub\flux2_9B"
os.makedirs(outdir, exist_ok=True)

snapshot_download(
    repo_id=repo_id,
    local_dir=outdir,
    allow_patterns=[f"{d}/*" for d in directorys] + ["model_index.json"],
    token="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",  # il tuo token
)
input("completato")

from optimum.quanto import freeze, qfloat8, quantize
from PIL import Image, ImageTk
from transformers import MarianMTModel, MarianTokenizer
import gc
import traceback
import os
import gc
import traceback
import torch
from PIL import Image
from diffusers import Flux2KleinPipeline
from optimum.quanto import freeze, qfloat8, quantize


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

import torch
from diffusers import Flux2KleinPipeline
def flux2():
    global job, imgs, jobs, LORA_DIR, lora_name

    # ---------- 1. Traduzione prompt ----------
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

    device = "cuda"
    dtype = torch.bfloat16

    # ---------- 2. Generazione immagini ----------
    # una pipeline per ogni LoRA diversa
    groups = {}
    for k, job in enumerate(jobs):
        groups.setdefault(job["lora"], []).append(k)

    for lora_name, indexes in groups.items():
        print(f"→ Caricamento pipeline per LoRA: {lora_name}")

        pipe = Flux2KleinPipeline.from_pretrained(
            "black-forest-labs/FLUX.2-klein-base-9B", torch_dtype=dtype
        )

        if lora_name != "nolora":
            path_lora = os.path.join(LORA_DIR, lora_name + ".safetensors")
            pipe.load_lora_weights(path_lora, adapter_name="lora1")
            # fondo la LoRA nei pesi PRIMA di quantizzare
            pipe.fuse_lora(adapter_names=["lora1"], lora_scale=0.8)
            pipe.unload_lora_weights()

        print(f"transformer originale: {size_mb(pipe.transformer):.0f} MB")
        quantize(pipe.transformer, weights=qfloat8)
        freeze(pipe.transformer)
        quantize(pipe.text_encoder, weights=qfloat8)
        freeze(pipe.text_encoder)
        print(f"transformer quantizzato: {size_mb(pipe.transformer):.0f} MB")
        print(f"text_encoder quantizzato: {size_mb(pipe.text_encoder):.0f} MB")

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

            image = pipe(
                prompt=prompt,
                image=pil_imgs if len(pil_imgs) > 1 else pil_imgs[0],
                height=hg,
                width=wg,
                guidance_scale=4.0,
                num_inference_steps=job["steps"],
                generator=torch.Generator(device=device).manual_seed(job.get("seed", 0)),
            ).images[0]

            out_path = job.get("output") or f"flux-klein_{k}.png"
            image.save(out_path)
            print(f"[{k}] salvata: {out_path}")

            print(f"VRAM picco allocata: {torch.cuda.max_memory_allocated() / 1024**2:.0f} MB")
            print(f"VRAM picco riservata: {torch.cuda.max_memory_reserved() / 1024**2:.0f} MB")

        del pipe
        gc.collect()
        torch.cuda.empty_cache()
        print(f"→ Pipeline {lora_name} scaricata\n")