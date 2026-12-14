"""
Ritaglia le persone trovate in tutte le foto NEF di una cartella.

Installazione:
    pip install ultralytics opencv-python rawpy

Uso:
    python crop_persone.py
"""

from pathlib import Path

import cv2
import rawpy
from ultralytics import YOLO

CARTELLA = Path("barbara")           # cartella con i file .NEF
CARTELLA_OUT = CARTELLA / "barbara_crop"
MODELLO = "yolov8n.pt"
SOGLIA = 0.25
CLASSE_PERSONA = 0                    # nel dataset COCO la classe 0 è "person"
MARGINE = 0.05                        # margine extra attorno al ritaglio (5%)


def leggi_nef(percorso):
    """Legge un file NEF e lo restituisce come immagine BGR (numpy array)."""
    with rawpy.imread(str(percorso)) as raw:
        rgb = raw.postprocess(use_camera_wb=True, output_bps=8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def rileva_persone(modello, immagine, soglia=SOGLIA):
    """Restituisce una lista di (x1, y1, x2, y2, confidenza)."""
    risultati = modello.predict(
        source=immagine,
        classes=[CLASSE_PERSONA],
        conf=soglia,
        verbose=False,
    )
    persone = []
    for box in risultati[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        persone.append((x1, y1, x2, y2, float(box.conf[0])))
    return persone


def ritaglia(immagine, box, margine=MARGINE):
    h, w = immagine.shape[:2]
    x1, y1, x2, y2, _ = box
    mx, my = int((x2 - x1) * margine), int((y2 - y1) * margine)
    x1, y1 = max(0, x1 - mx), max(0, y1 - my)
    x2, y2 = min(w, x2 + mx), min(h, y2 + my)
    return immagine[y1:y2, x1:x2]

from tqdm import tqdm
def main():
    if not CARTELLA.is_dir():
        raise SystemExit(f"Cartella non trovata: {CARTELLA.resolve()}")

    CARTELLA_OUT.mkdir(parents=True, exist_ok=True)
    modello = YOLO(MODELLO)

    # .nef e .NEF (senza duplicati su Windows, dove il confronto non distingue maiuscole)
    file_nef = sorted(p for p in CARTELLA.iterdir() if p.suffix.lower() == ".nef")
    print(f"Trovati {len(file_nef)} file NEF")

    for percorso in tqdm(file_nef,desc="Leggi foto Nef"):
        try:
            immagine = leggi_nef(percorso)
        except Exception as e:
            print(f"{percorso.name}: errore di lettura ({e})")
            continue

        persone = rileva_persone(modello, immagine)
        print(f"{percorso.name}: {len(persone)} persone")

        for n, box in tqdm(enumerate(persone, start=1),desc="Croppa foto barbara"):
            crop = ritaglia(immagine, box)
            out = CARTELLA_OUT / f"{percorso.stem}_persona{n}.jpg"
            cv2.imwrite(str(out), crop)


if __name__ == "__main__":
    main()


