# SignBridge — Sign Alphabet Recognition

Webcam application for recognising ASL alphabet signs. It detects real hand
landmarks with MediaPipe, classifies the alphabet sign using a model trained
from your samples, and records the annotated result as an MP4 video.

## Project map

| File or folder | Used for |
| --- | --- |
| `dedact.py` | Basic hand-detector diagnostic. It confirms that hands, not faces, are detected. |
| `src/alphabet/` | The current alphabet-recognition application. Use these scripts for the hackathon project. |
| `src/alphabet/collect_alphabet_data.py` | Opens the webcam and saves labeled hand-landmark examples for each selected letter. |
| `src/alphabet/train_alphabet_model.py` | Trains `models/alphabet_model.pkl` from the collected alphabet samples. |
| `src/alphabet/predict_alphabet.py` | Recognises signs live and saves the displayed result as an MP4. |
| `src/alphabet/alphabet_utils.py` | Shared hand-landmark, normalization, and skeleton-drawing code. |
| `data/alphabet/` | Your training examples, grouped by letter: `A/`, `B/`, … `Z/`. |
| `models/hand_landmarker.task` | Official MediaPipe hand detector used by all live scripts. |
| `models/alphabet_model.pkl` | Your trained alphabet classifier. It is created after training. |
| `outputs/videos/` | Saved annotated prediction videos (`alphabet_prediction_*.mp4`). |
| `src/legacy/` | Earlier experimental word/gesture video scripts. Keep them separate from the alphabet demo. |
| `data/legacy/` | Input and processed data used only by the earlier experimental scripts. |
| `requirements.txt` | Python packages the project needs. |
| `pyproject.toml` | Basic Python project configuration. |
| `AGENTS.md` | Instructions for coding assistants; not part of the application. |
| `graphify-out/`, `.opencode/` | Development-tool metadata; not needed to run the app. |

## Run the alphabet project

Run all commands from this project folder:

```powershell
cd C:\Users\dharu\Downloads\sign\sign
```

### 1. Collect examples for every letter

```powershell
..\venv\Scripts\python.exe src\alphabet\collect_alphabet_data.py
```

Press `A`–`Z` to select the letter being signed, then press `Space` to save
250 samples. Change your hand position, distance, and small rotation while it
records. Repeat for every letter. Use 2–3 different people for a stronger
hackathon model.

### 2. Train the model

```powershell
..\venv\Scripts\python.exe src\alphabet\train_alphabet_model.py
```

### 3. Recognise signs and save a video

```powershell
..\venv\Scripts\python.exe src\alphabet\predict_alphabet.py
```

Press `q` in the prediction window to finish. The MP4 is saved in
`outputs/videos/`.

## Important limitation

This classifier is designed for held, static signs. ASL `J` and `Z` use hand
movement, so they need a separate sequence/video model and recorded motion
examples for reliable recognition.
