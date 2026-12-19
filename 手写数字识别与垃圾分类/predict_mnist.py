"""用十个分类器识别单张手写数字图像。"""
from pathlib import Path

from digit_inference import DigitClassifier


_MANIFEST = Path(__file__).resolve().parent / "results" / "deploy" / "mnist.json"
_predictor = None


def predict(image):
    """输入黑底亮字的 PIL 图像或数组，返回 0 到 9 之间的整数。"""
    global _predictor
    if _predictor is None:
        _predictor = DigitClassifier(_MANIFEST)
    return _predictor.predict(image)
