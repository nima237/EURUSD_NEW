# model/transformers/__init__.py
from .vanilla import TSTModel
from .patchtst import PatchTSTModel
from .autoformer import AutoformerModel
from .informer import InformerModel
from .tft import TFTModel

REGISTRY = {
    "tst": TSTModel,
    "patchtst": PatchTSTModel,
    "autoformer": AutoformerModel,
    "informer": InformerModel,
    "tft": TFTModel,
} 