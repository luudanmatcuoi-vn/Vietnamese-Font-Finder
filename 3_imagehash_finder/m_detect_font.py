import sys, re, json, os
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import imagehash
from scipy import ndimage

global_font = "Inconsolata-Bold.ttf"
VALID_CHARACTERS = set(
    [chr(g) for g in range(97, 123)]
    + [chr(ga) for ga in range(65, 91)]
    + list("0123456789")
    + ["ư", "đ", "Đ", "ơ", "Ư", "Ơ", ".", ",", "?", "-"]
)
ZERO_HASH = "0000000000000000"


def get_image(image_path):
    with Image.open(image_path) as image:
        img = image.convert("L")
        im_arr = np.array(img, dtype=np.uint8)
        im_arr[im_arr < 100] = 0
    return np.array(im_arr, dtype=bool)


def make_seperate_img(np_img, box, label, extend=False):
    if extend:
        sub = np.copy(np_img[box[1]:box[3] + 2, box[0]:box[2] + 2])
    else:
        sub = np.copy(np_img[box[1]:box[3], box[0]:box[2]])
    if isinstance(label, (list, tuple, set)):
        mask = np.isin(sub, list(label))
    else:
        mask = (sub == label)
    return (mask.astype(np.uint8)) * 255


if __name__ == "__main__":
    image_path = "m_test_find_font.jpeg"

    image = get_image(image_path)
    img = Image.open(image_path)
    font = ImageFont.truetype(global_font, 20)

    label_img, num_features = ndimage.label(image, structure=[[0,1,0],[1,1,1],[0,1,0]])
    bounding_box = ndimage.find_objects(label_img)

    for g in range(1, num_features + 1):
        box = [bounding_box[g-1][1].start, bounding_box[g-1][0].start, bounding_box[g-1][1].stop, bounding_box[g-1][0].stop]
        draw = ImageDraw.Draw(img)
        draw.text((box[0], box[1]), str(g), (255), font=font)

    text_result = "17 Q,29 u,25 a,26 n,20 b,27 a,19 F,21 R,23 E,18 Y"
    text_result = [{"id": int(a.split(" ")[0]), "text": a.split(" ")[1]} for a in text_result.split(",")]
    # Filter out unsupported characters outside the 72-character database set
    text_result = [t for t in text_result if t["text"] in VALID_CHARACTERS]

    for t in text_result:
        g = t["id"]
        box = [bounding_box[g-1][1].start, bounding_box[g-1][0].start, bounding_box[g-1][1].stop, bounding_box[g-1][0].stop]
        t["hash"] = imagehash.phash(Image.fromarray(make_seperate_img(label_img, box, g)))

    with open('font_hash.json', 'r', encoding="utf-8") as f:
        font_data = json.load(f)

    font_result = []
    for f in font_data.keys():
        score = 0
        safe_score = 0
        safe_chars = 0
        for t in text_result:
            hex_str = font_data[f].get(t["text"])
            if hex_str is None:
                continue
            dist = abs(imagehash.hex_to_hash(hex_str) - t["hash"])
            score += dist
            if hex_str != ZERO_HASH:
                safe_score += dist
                safe_chars += 1
        font_result.append({
            "font": f,
            "score": float(score),
            "safe_score": float(safe_score),
            "safe_chars": safe_chars,
            "safe_avg": float(safe_score / safe_chars) if safe_chars > 0 else None,
        })

    font_result = sorted(font_result, key=lambda d: d['score'])[:20]
    print(font_result)
