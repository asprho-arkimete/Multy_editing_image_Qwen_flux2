import json
import subprocess
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk
from urllib.request import urlopen

from moviepy import (AudioFileClip, CompositeVideoClip, VideoFileClip,
                     concatenate_videoclips)
from PIL import Image, ImageTk
from tkinterdnd2 import DND_FILES, TkinterDnD

# ---------------------------------------------------------------- impostazioni
DIM = 256                      # lato dell'anteprima
COLORE_SELEZIONE = "#87ceeb"   # celeste
ESTENSIONI = (".mkv", ".mp4", ".mov", ".avi")
ESTENSIONI_AUDIO = (".wav", ".mp3")

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
LINK = "https://video.a2e.ai/image-to-video"
PORTA = 9222
PROFILO = Path.home() / "edge_a2e"   # profilo Edge dedicato al programma

# ---------------------------------------------------------------------- stato
clips = []                 # canvas blu presenti nella timeline
current_path_clip = None   # percorso della clip selezionata
video = None               # video aperto per l'anteprima
current_path_audio = None  # audio da usare nel rendering


# ------------------------------------------------------------------- funzioni
def mostra_frame(numero):
    """Mostra nell'anteprima il fotogramma richiesto."""
    if video is None:
        return

    # get_frame vuole il tempo in secondi, non il numero del fotogramma
    img = Image.fromarray(video.get_frame(int(numero) / video.fps))
    img.thumbnail((DIM, DIM), Image.Resampling.BICUBIC)  # mantiene le proporzioni

    anteprima.delete("all")
    anteprima.foto = ImageTk.PhotoImage(img)  # senza riferimento l'immagine sparisce
    anteprima.create_image(DIM // 2, DIM // 2, image=anteprima.foto)


def f_select_clip(clip_blu, clip_rossa):
    """Evidenzia la clip cliccata e la carica nell'anteprima."""
    global current_path_clip, video

    for clip in clips:
        clip.config(bg="blue")
    clip_blu.config(bg=COLORE_SELEZIONE)

    current_path_clip = getattr(clip_rossa, "path", None)
    print(f"Current Path clip: {current_path_clip}")

    if video is not None:    # chiude il video precedente
        video.close()
        video = None

    anteprima.delete("all")
    scorri_frames.set(0)

    if current_path_clip is None:   # riquadro ancora vuoto
        scorri_frames.config(to=0)
        return

    video = VideoFileClip(current_path_clip)
    totale = int(video.duration * video.fps)
    scorri_frames.config(to=max(totale - 1, 0))
    mostra_frame(0)


def f_drag_and_drop(event, clip_blu, clip_rossa):
    """Carica il video trascinato nel riquadro e lo seleziona."""
    # event.data può contenere più percorsi: splitlist gestisce anche gli spazi
    for path in window.tk.splitlist(event.data):
        if path.lower().endswith(ESTENSIONI):
            break
    else:
        print("File non supportato")
        return

    with VideoFileClip(path) as clip:
        immagine = Image.fromarray(clip.get_frame(0))  # primo fotogramma
    immagine.thumbnail((170, 170), Image.Resampling.BICUBIC)

    clip_rossa.delete("all")
    clip_rossa.config(bg="black")
    clip_rossa.foto = ImageTk.PhotoImage(immagine)
    clip_rossa.create_image(85, 85, image=clip_rossa.foto)
    clip_rossa.path = path   # ogni riquadro ricorda il proprio video
    clip_blu.path = path     # stesso percorso, usato per il rendering

    f_select_clip(clip_blu, clip_rossa)


def aggiungi_clip():
    """Aggiunge un riquadro vuoto alla timeline."""
    clip_blu = tk.Canvas(pannello_timeline, width=180, height=180, bg="blue",
                         highlightthickness=0)
    clip_rossa = tk.Canvas(clip_blu, width=170, height=170, bg="red",
                           highlightthickness=0)
    clip_rossa.place(relx=0.5, rely=0.5, anchor="center")
    clip_rossa.create_text(85, 85, text="Trascina qui\nla clip", justify="center")

    clip_rossa.drop_target_register(DND_FILES)
    clip_rossa.dnd_bind("<<Drop>>",
                        lambda event: f_drag_and_drop(event, clip_blu, clip_rossa))
    clip_rossa.bind("<Button-1>",
                    lambda event: f_select_clip(clip_blu, clip_rossa))

    # una accanto all'altra, con 10 px di spazio
    x = 10 + len(clips) * 190
    pannello_timeline.create_window(x, 10, window=clip_blu, anchor="nw")
    clip_blu.path = None     # riquadro ancora vuoto
    clips.append(clip_blu)

    larghezza = max(1300, x + 190)
    pannello_timeline.config(scrollregion=(0, 0, larghezza, 200))
    pannello_timeline.xview_moveto(1)   # mostra l'ultima clip aggiunta


def schede_aperte():
    """Elenco delle schede dell'Edge avviato con la porta di debug."""
    try:
        with urlopen(f"http://127.0.0.1:{PORTA}/json/list", timeout=1) as r:
            return json.load(r)
    except OSError:          # Edge con porta di debug non è in esecuzione
        return []


def f_A2E():
    """Porta in primo piano la scheda di A2E, oppure la apre."""
    for scheda in schede_aperte():
        if scheda.get("type") == "page" and scheda.get("url", "").startswith(LINK):
            urlopen(f"http://127.0.0.1:{PORTA}/json/activate/{scheda['id']}",
                    timeout=1).close()
            return

    subprocess.Popen([
        EDGE,
        f"--remote-debugging-port={PORTA}",
        f"--user-data-dir={PROFILO}",
        LINK,
    ])


# ---------------------------------------------------------------- interfaccia
window = TkinterDnD.Tk()   # al posto di tk.Tk(), serve per il drag and drop
window.title("Edit video")
window.geometry("1324x900")
window.resizable(False, False)

# canvas rossa: anteprima
anteprima = tk.Canvas(window, width=DIM, height=DIM, bg="red")
anteprima.grid(row=0, column=0, sticky="nw", padx=5, pady=5)

# timeline con le clip
frame_pannello = tk.Frame(window)
frame_pannello.grid(row=1, column=0, sticky="nw", padx=2, pady=2)

pannello_timeline = tk.Canvas(frame_pannello, width=1300, height=200, bg="gray",
                              highlightthickness=0)
pannello_timeline.grid(row=0, column=0, sticky="nw")

scroll_x = ttk.Scrollbar(frame_pannello, orient="horizontal",
                         command=pannello_timeline.xview)
scroll_x.grid(row=1, column=0, sticky="ew")
pannello_timeline.config(xscrollcommand=scroll_x.set)

# pulsanti e cursore dei fotogrammi
frame_button = tk.Frame(window)
frame_button.grid(row=2, column=0, sticky="nw", padx=2, pady=2)

aggiungi = tk.Button(frame_button, text="Aggiungi", bg="#d9b3ff", command=aggiungi_clip)
aggiungi.grid(row=0, column=0, sticky="nw", padx=2, pady=2)

A2E = tk.Button(frame_button, text="A2E", command=f_A2E,
                bg="#ff8400", fg="#5400ff",
                font=("Comic Sans MS", 14, "bold"), width=10)
A2E.grid(row=0, column=1, sticky="nw", padx=2, pady=2)

scorri_frames = tk.Scale(frame_button, from_=0, to=0, orient="horizontal",
                         length=600, command=mostra_frame)
scorri_frames.grid(row=0, column=2, sticky="nw", padx=10, pady=2)

def f_salva():
    """Salva il fotogramma selezionato alla risoluzione originale."""
    if video is None:
        print("Nessuna clip selezionata")
        return

    cartella = Path("outputs") / "cortometraggio"
    cartella.mkdir(parents=True, exist_ok=True)

    # cerca il primo nome libero
    k = 1
    while (out := cartella / f"frame_estratto{k}.png").exists():
        k += 1

    frame = video.get_frame(scorri_frames.get() / video.fps)
    Image.fromarray(frame).save(out)
    print(f"Salvato: {out.resolve()}")


salva = tk.Button(frame_button, text="Salva Frame", bg= 'light green',command=f_salva)
salva.grid(row=1, column=0, sticky="nw", padx=2, pady=2)

def f_fileaudio():
    """Sceglie un file audio, oppure estrae l'audio da un video."""
    global current_path_audio

    path = filedialog.askopenfilename(
        title="Apri File Audio",
        filetypes=[("Audio e video", "*.wav *.mp3 *.mp4 *.mov *.mkv *.avi")],
    )
    if not path:   # finestra chiusa senza scegliere
        return

    if path.lower().endswith(ESTENSIONI):        # è un video
        with VideoFileClip(path) as clip:
            if clip.audio is None:
                print("Il video non ha audio")
                return
            clip.audio.write_audiofile("audio_estratto.wav")
        current_path_audio = "audio_estratto.wav"
    elif path.lower().endswith(ESTENSIONI_AUDIO):
        current_path_audio = path
    else:
        print("Formato non supportato")
        return

    print(f"Audio: {current_path_audio}")


open_file_audio = tk.Button(frame_button, text="Apri File Audio", bg="yellow",
                            command=f_fileaudio)
open_file_audio.grid(row=1, column=1, sticky="nw", padx=2, pady=2)

second = tk.Entry(frame_button, width=10)
second.grid(row=1, column=2, sticky="nw", padx=2, pady=2)
second.insert(0, "0.5")


def f_taglio():
    """Elimina l'inizio dell'audio. Accetta secondi (0,5) o minuti:secondi (1:30)."""
    global current_path_audio

    if current_path_audio is None:
        print("Nessun file audio selezionato")
        return

    try:
        testo = second.get().strip().replace(",", ".")
        m, _, s = testo.rpartition(":")
        t = int(m or 0) * 60 + float(s)
    except ValueError:
        print("Tempo non valido")
        return

    # primo nome libero, per non sovrascrivere file esistenti
    k = 1
    while (out := Path(f"Audio_Tagliato{k}.wav")).exists():
        k += 1

    with AudioFileClip(current_path_audio) as audio:
        if not 0 <= t < audio.duration:
            print(f"Il tempo deve essere tra 0 e {audio.duration:.2f} secondi")
            return
        audio.subclipped(t).write_audiofile(str(out))

    current_path_audio = str(out.resolve())  # il prossimo taglio parte da qui
    print(f"Salvato: {current_path_audio}")


taglia = tk.Button(frame_button, text="Taglia inizio Audio", bg="light blue",
                   command=f_taglio)
taglia.grid(row=1, column=3, sticky="nw", padx=2, pady=2)

def paths_timeline():
    """Percorsi dei video nell'ordine della timeline, da sinistra a destra."""
    return [clip.path for clip in clips if clip.path is not None]


def f_rendering():
    """Unisce i video della timeline e aggiunge l'audio selezionato."""
    percorsi = paths_timeline()
    if not percorsi:
        print("Nessun video nella timeline")
        return

    for numero, percorso in enumerate(percorsi, start=1):
        print(f"{numero}. {percorso}")

    # primo nome libero, per non sovrascrivere file esistenti
    k = 1
    while (out := Path(f"video_completo{k}.mp4")).exists():
        k += 1

    print("Rendering...")
    sorgenti, pezzi = [], []
    audio = None
    try:
        for p in percorsi:
            originale = VideoFileClip(p)
            sorgenti.append(originale)
            clip = originale.without_audio()

            if not pezzi:              # il primo video decide le dimensioni
                wf, hf = clip.size

            w, h = clip.size
            if (w, h) != (wf, hf):
                if w > wf or h > hf:   # troppo grande: riduce senza deformare
                    clip = clip.resized(min(wf / w, hf / h))
                # centra il video su uno sfondo nero
                clip = CompositeVideoClip([clip.with_position("center")],
                                          size=(wf, hf), bg_color=(0, 0, 0))
            pezzi.append(clip)

        finale = concatenate_videoclips(pezzi)

        if current_path_audio is not None:
            audio = AudioFileClip(current_path_audio)
            durata = min(audio.duration, finale.duration)
            finale = finale.with_audio(audio.subclipped(0, durata))

        finale.write_videofile(str(out), codec="libx264", audio_codec="aac",
                               fps=sorgenti[0].fps)
        print(f"Salvato: {out.resolve()}")
    finally:                           # chiude i file solo alla fine
        for c in sorgenti:
            c.close()
        if audio is not None:
            audio.close()


rendering = tk.Button(frame_button, text="Rendering", bg="green",
                      command=f_rendering)
rendering.grid(row=2, column=0, sticky="nw", padx=2, pady=2)

window.mainloop()   # deve restare l'ultima riga



 