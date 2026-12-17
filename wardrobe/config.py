from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
WARDROBE_DIR = DATA_DIR / "wardrobes"   # data/wardrobes/<name>/<category>/<item>.jpg
LABEL_DIR = DATA_DIR / "labels"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

CATEGORIES = ("top", "bottom", "shoes")
# Index order matters: it is the pair-type one-hot used by the scorer.
PAIRS = (("top", "bottom"), ("bottom", "shoes"), ("top", "shoes"))
PAIR_NAMES = ("top-bottom", "bottom-shoes", "top-shoes")

IMG_SIZE = 224
BACKBONES = ("mobilenetv2", "resnet50", "efficientnetb0")
DEFAULT_BACKBONE = "mobilenetv2"

KMEANS_K = 3           # clusters for dominant colour
PCA_COMPONENTS = 32    # embedding compression before pairwise features
TOP_K = 3              # K for Precision/Recall/NDCG @K
SEED = 42

# H&M product_type_name -> category. Check against your copy of articles.csv.
HM_TYPE_TO_CATEGORY = {
    "T-shirt": "top", "Shirt": "top", "Blouse": "top", "Sweater": "top",
    "Vest top": "top", "Top": "top", "Hoodie": "top", "Cardigan": "top",
    "Polo shirt": "top",
    "Trousers": "bottom", "Skirt": "bottom", "Shorts": "bottom",
    "Leggings/Tights": "bottom",
    "Sneakers": "shoes", "Boots": "shoes", "Sandals": "shoes",
    "Ballerinas": "shoes", "Pumps": "shoes", "Flat shoe": "shoes",
    "Heeled sandals": "shoes",
}
