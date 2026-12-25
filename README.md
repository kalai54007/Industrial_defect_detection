# Industrial Defect Detection

Inspect a top-down photo of a bottle opening for breakage or contamination. The Streamlit app predicts one of four classes and displays the original photo, a binary defect mask and a red overlay showing the predicted defect location.

On 44 held-out images, the Keras classifier correctly classified **40 of 44 bottles**. U-Net achieved **66.75% foreground IoU**. Low light and image noise substantially reduced localization quality. See [test results](#test-results) before interpreting predictions.

## Run the app locally

Use Python 3.12 on Windows. Open PowerShell in the project folder containing `app.py` and `requirements.txt`.

### 1. Add the trained models

Create a `models` folder beside `app.py`. Place both TensorFlow Lite exports in it, keeping these exact names.

| File | Purpose |
| --- | --- |
| `models/classifier_fp16.tflite` | Predicts the bottle class |
| `models/unet_fp16.tflite` | Predicts a defect probability for each pixel |

If the files are still in Colab, run this cell after converting both models to FP16. Allow both downloads in your browser.

```python
from google.colab import files

files.download("classifier_fp16.tflite")
files.download("unet_fp16.tflite")
```

### 2. Install dependencies and launch

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501). The app uses Streamlit, LiteRT, NumPy and Pillow. The commands run the virtual environment's Python directly, so PowerShell activation is optional.

### 3. Inspect an image

Upload a PNG or JPEG showing the bottle opening from above. Use even lighting and a similar camera angle to the training images.

- **Product status** comes from the classifier. A defective bottle also receives a defect category.
- **Segmentation mask** shows predicted defective pixels in white and background in black.
- **Defect overlay** marks the same pixels in red on the original image.

The two models make independent predictions. If the classifier predicts a good bottle while U-Net highlights a region, or a defect is classified but the mask is empty, the app flags the disagreement for manual review.

## Dataset and split

The project uses the bottle category of [MVTec AD on Hugging Face](https://huggingface.co/datasets/foersben/mvtec-ad/tree/main/bottle). Each defective image has a pixel-level annotation. Normal images receive an empty mask during preprocessing.

| Class ID | Dataset label | App label | Images | Annotated masks |
| --- | --- | --- | ---: | ---: |
| 0 | `broken_large` | Broken Large | 20 | 20 |
| 1 | `broken_small` | Broken Small | 22 | 22 |
| 2 | `contamination` | Contamination | 21 | 21 |
| 3 | `good` | Good | 229 | 0 |
| | **Total** | | **292** | **63** |

The original MVTec AD training folder contains only normal bottles. For supervised learning, the notebook combines the original training and test folders and creates a **custom stratified split** with `random_state=42`. The classifier and U-Net use the same split.

| Split | Images | Use |
| --- | ---: | --- |
| Training | 204 | Fit model weights and apply augmentation |
| Validation | 44 | Select checkpoints and compare classifiers |
| Test | 44 | Measure performance on held-out images |

These results apply to the custom split and cannot be compared directly with the official MVTec AD anomaly detection benchmark. Preserve the split assignments when reproducing the experiment. The random seed alone cannot guarantee identical assignments if the input file order changes.

### Export the actual test images

Run this cell in the original Colab session while `test_df` and the source images are available. Extract the ZIP locally and upload individual images to the app. Each filename includes the true class for comparison.

```python
from zipfile import ZipFile
from google.colab import files

with ZipFile("Test_Images.zip", "w") as archive:
    for index, row in test_df.iterrows():
        archive.write(row["image_path"], f"{row['label']}_{index}.png")

files.download("Test_Images.zip")
```

## Training and inference

1. **Preprocess images.** Resize RGB images to 224 × 224 and scale pixel values to the range 0–1. Resize masks using nearest-neighbor interpolation to preserve binary labels.
2. **Train the classifiers.** Compare a custom CNN with an ImageNet-pretrained MobileNetV2. Train the new classification head first, then fine-tune selected layers near the output. Use training-only class weights, flips, rotation, zoom and brightness changes.
3. **Select the classifier.** Compare validation macro F1 scores so each of the four classes contributes equally. Save the selected model as `best_classifier.keras`.
4. **Train U-Net.** Oversample defective training examples and apply matching flips and rotations to images and masks. Use binary cross-entropy plus Dice loss. Save the checkpoint with the highest validation foreground IoU as `best_unet.keras`.
5. **Export for inference.** Convert both networks to TensorFlow Lite with FP16 weight quantization. The app passes normalized RGB input to both models and marks pixels with a U-Net score above 0.5 as defective.

Keep the class ID order in the dataset table when replacing the classifier. The MobileNetV2 model includes its own additional rescaling layer.

## Test results

The following results come from the **Keras models before conversion**. Each condition uses the same 44 held-out images. Precision, recall and F1 are macro averages across the four classes. Foreground IoU measures the total overlap between predicted and annotated defect pixels divided by their union across the test set.

| Image condition | Accuracy | Precision | Recall | F1 | Foreground IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 90.91% | 77.50% | 76.35% | 75.58% | 66.75% |
| Low brightness | 93.18% | 82.62% | 79.17% | 80.59% | 5.12% |
| High brightness | 90.91% | 80.00% | 83.95% | 79.66% | 55.87% |
| Gaussian noise | 13.64% | 16.92% | 50.00% | 22.32% | 25.72% |

Brightness tests multiplied normalized pixel values by 0.6 or 1.4. The noise test added zero-mean Gaussian noise with a standard deviation of 0.05. All perturbed values were clipped to the range 0–1.

### Model size and latency

| Keras model | Saved file size | Mean inference time per image |
| --- | ---: | ---: |
| Selected classifier | 9.80 MiB | 205.94 ms |
| U-Net | 22.31 MiB | 74.26 ms |

The Colab runtime had a GPU available. Each model was timed separately over 50 single-image runs after five warm-up calls. These timings exclude upload, preprocessing and interface rendering. FP16 file sizes, latency and prediction quality remain unverified. Benchmark the FP32 and FP16 exports on the same device before claiming a speedup.

## Limitations

- **Low light can hide defects in the mask.** Classification accuracy reached 93.18% under reduced brightness, yet foreground IoU fell to 5.12%. A correct class prediction does not establish that the highlighted location is accurate.
- **Noise can change the predicted class.** With Gaussian noise, only 6 of 44 images were classified correctly.
- **The test set is small.** Each defect category has only a few held-out examples. A single error can substantially change per-class recall.

Use this project as a bottle inspection demonstration. The results do not support automated accept or reject decisions under uncontrolled lighting or camera noise.
