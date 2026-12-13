# Manmade vs. Natural Structure Detection in Aerial Imagery Using Semantic Segmentation

A U-Net (ResNet-34 encoder) that labels every pixel of an aerial image as **Manmade** (buildings, roads) or **Natural** (woodland, water, fields). Trained on the [LandCover.ai](https://landcover.ai.linuxpolska.com/) dataset.

## Results

Test set: 1,602 chips of 512×512 px.

| Metric | Score | Target |
|---|---|---|
| Mean IoU | **0.853** | ≥ 0.80 ✅ |
| Mean F1 | **0.915** | ≥ 0.88 ✅ |
| Manmade IoU | 0.716 | |
| Precision / Recall (manmade) | 0.849 / 0.821 | |

Buildings are detected well (88% recall). Roads are harder (79%), especially dirt roads and roads under trees.

## Setup

```bash
git clone https://github.com/utthee/Manmade-vs.-Natural-Structure-Detection-in-Aerial-Imagery-Using-Semantic-Segmentation.git
cd Manmade-vs.-Natural-Structure-Detection-in-Aerial-Imagery-Using-Semantic-Segmentation
python -m venv .venv
source .venv/Scripts/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Download [landcover.ai.v1.zip](https://landcover.ai.linuxpolska.com/download/landcover.ai.v1.zip) and extract it into `data/raw/`.

## Usage

```bash
python prepare_data.py          # cut images into 512x512 chips
python train.py                 # train the model
python evaluate.py              # test-set results
python predict.py image.jpg     # predict on any image
python demo.py                  # web demo at http://127.0.0.1:7860
```

## References

- Boguszewski et al., "LandCover.ai: Dataset for Automatic Mapping of Buildings, Woodlands, Water and Roads from Aerial Imagery," CVPR Workshops, 2021.
- [segmentation-models-pytorch](https://github.com/qubvel-org/segmentation_models.pytorch)
- Philippine imagery: Google Earth, © Google (not redistributed).