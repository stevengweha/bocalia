import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import tensorflow as tf
import torch
import torchvision.models as models
from tensorflow import keras


BASE_DIR = Path(__file__).resolve().parent
CLOUD_MODEL_PATH = BASE_DIR / "models" / "complete_resnet18_model.pt"
DIGIT_MODEL_PATH = BASE_DIR / "models" / "visu_number_CNN.keras"
CLOUD_CLASSES = [
    "cirriform clouds",
    "clear sky",
    "cumulonimbus clouds",
    "cumulus clouds",
    "high cumuliform clouds",
    "stratiform clouds",
    "stratocumulus clouds",
]


def load_cloud_model():
    torch.serialization.add_safe_globals([models.resnet.ResNet])
    checkpoint = torch.load(
        CLOUD_MODEL_PATH, map_location="cpu", weights_only=False
    )
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model = models.resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, len(CLOUD_CLASSES))
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model = checkpoint
    return model.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "models")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cloud_model = load_cloud_model()
    torch.onnx.export(
        cloud_model,
        torch.zeros(1, 3, 224, 224),
        args.output_dir / "cloud_model.onnx",
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    digit_model = keras.models.load_model(DIGIT_MODEL_PATH)

    @tf.function(
        input_signature=[
            tf.TensorSpec((None, 28, 28, 1), tf.float32, name="image")
        ]
    )
    def predict_digits(image):
        return digit_model(image, training=False)

    with tempfile.TemporaryDirectory() as temp_dir:
        tf.saved_model.save(
            digit_model,
            temp_dir,
            signatures={"serving_default": predict_digits},
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "tf2onnx.convert",
                "--saved-model",
                temp_dir,
                "--signature_def",
                "serving_default",
                "--opset",
                "17",
                "--output",
                str(args.output_dir / "digit_model.onnx"),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
