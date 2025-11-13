# Simple Video Anomaly Detection (Classical OpenCV)

This is a **minimal** project for a course assignment. No deep learning, only classical CV:
- Background subtraction (MOG2)
- Contours → bounding boxes
- Centroid tracking (very simple)
- Rule-based events: **run**, (optional) **crowd**, (optional) **fall**

## Quickstart (Conda)
```bash
conda env create -f environment.yml
conda activate surv-ano
# Or: pip install -r requirements.txt
```

## Run
```bash
# put an input video into data/
python -m src.main --input data/sample.mp4 --output outputs/out.mp4
```

## Labels (optional, for evaluation)
Create `labels.csv` with temporal segments:
```
video,t_start,t_end,type
sample.mp4,3.2,5.9,run
sample.mp4,15.0,18.0,crowd
```
