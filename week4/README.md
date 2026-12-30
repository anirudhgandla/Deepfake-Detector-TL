# Deepfake detection for photos and short videos

A Streamlit research demo by Gandla Anirudh, IIT Roorkee. It uses MediaPipe to find faces and a pretrained Vision Transformer to estimate whether each face appears manipulated. A low score cannot establish authenticity.

## Try it

1. Choose **Image Detection** for a JPG or PNG, or **Video Detection** for an MP4, MOV or AVI. Use only media you have permission to upload. The upload limit is 40 MB.
2. For a photo, select **Analyse image**. Compare the full photo with each face crop. If the labels disagree, treat the result as inconclusive.
3. For a video, start with 10 frames and Maximum. Select **Analyse video**. Read the frame chart alongside the number of frames with faces. A single high score can change the prediction.

## How it works

OpenCV samples 5 to 30 evenly spaced frames, capped at the available frame count. MediaPipe BlazeFace locates faces in each frame. The app crops each bounding box, converts BGR to RGB and runs [the pretrained classifier](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model) in inference mode. Softmax converts its two outputs to scores labelled Realism and Deepfake.

For video, the highest face score represents each frame. Frames without faces are skipped. If none has a face, the result is inconclusive. Maximum selects the highest frame score, Mean averages all scored frames, and Top 3 averages up to three highest scores. A video score of 50% or higher triggers the Fake label. These scores are not calibrated probabilities.

## What the evaluation showed

On 106 SDFVD videos (53 genuine and 53 manipulated), we sampled 10 frames per video. Four videos had no detected faces. We counted these in the denominator and gave no credit for them.

| Method | Correct | Accuracy |
| --- | ---: | ---: |
| Maximum | 61/106 | 57.55% |
| Top 3 average | 56/106 | 52.83% |
| Mean | 55/106 | 51.89% |

| Actual class | Called real | Called fake | Inconclusive |
| --- | ---: | ---: | ---: |
| Genuine | 39 | 12 | 2 |
| Manipulated | 29 | 22 | 2 |

Maximum caught 22 of 53 manipulated videos (41.51%). It also flagged 12 genuine videos. We selected Maximum on this same dataset, so a new evaluation set is needed to estimate generalization. These figures do not measure photo accuracy. The model sees individual frames and does not check audio or motion.

Run `python metrics.py` to reproduce the tables from the saved scores in [aggregation_results.csv](aggregation_results.csv). No source media is included.

## Run locally

Use Python 3.13 and a new virtual environment. On Windows PowerShell, run these commands from the week4 directory.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
~~~

The first analysis needs internet access to download the classifier. Later requests reuse the cached model. The face detector weights are included. Use smaller clips if memory is limited. Photos are limited to 16 megapixels and sampled video frames to an estimated 240 MiB. The app attempts to remove each temporary video after analysis.

## Streamlit Community Cloud

Select branch feature/25116035-Anirudh-Week4, entry point week4/app.py and Python 3.13. The requirements file lists Python dependencies, including CPU builds of PyTorch. The packages.txt file lists Linux libraries. Both upload widgets enforce a 40 MB limit.
