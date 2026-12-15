from flask import Flask, render_template, request, jsonify
import numpy as np
import PIL.Image as Image
import PIL.ImageDraw as ImageDraw
import PIL.ImageFont as ImageFont
import PIL.ImageOps as ImageOps
import imagehash
from scipy import ndimage
import json
import io
import base64
import os
import urllib.parse
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FONT_DATA_PATH = os.path.join(BASE_DIR, 'font_hash.json')
ZERO_HASH = '0000000000000000'
VALID_CHARACTERS = set(
    [chr(g) for g in range(97, 123)]
    + [chr(ga) for ga in range(65, 91)]
    + list('0123456789')
    + ['ư', 'đ', 'Đ', 'ơ', 'Ư', 'Ơ', '.', ',', '?', '-']
)

_FONT_DATA_CACHE = None


def load_font_database():
    """Load and cache font_hash.json in memory."""
    global _FONT_DATA_CACHE
    if _FONT_DATA_CACHE is None:
        with open(FONT_DATA_PATH, 'r', encoding='utf-8') as f:
            _FONT_DATA_CACHE = json.load(f)
    return _FONT_DATA_CACHE


def prepare_image(img):
    """Safely normalize Palette ('P') and transparent ('RGBA'/'LA') images before rotation or thresholding."""
    has_transparency = img.mode in ('RGBA', 'LA') or (img.mode == 'P' and 'transparency' in img.info)
    if has_transparency:
        rgba = img.convert('RGBA')
        arr = np.array(rgba)
        alpha = arr[:, :, 3]
        opaque_mask = alpha > 0
        if np.any(alpha < 255) and np.any(opaque_mask):
            # Choose contrasting background so transparent areas never merge with text
            opaque_luma = (
                0.299 * arr[:, :, 0][opaque_mask]
                + 0.587 * arr[:, :, 1][opaque_mask]
                + 0.114 * arr[:, :, 2][opaque_mask]
            )
            bg_val = 0 if float(np.mean(opaque_luma)) > 127.0 else 255
        else:
            bg_val = 255
        bg = Image.new('RGBA', rgba.size, (bg_val, bg_val, bg_val, 255))
        return Image.alpha_composite(bg, rgba).convert('RGB')

    if img.mode not in ('RGB', 'L'):
        return img.convert('RGB')
    return img


def get_border_fillcolor(img):
    """Estimate background fill color from image border pixels for safe rotation."""
    gray = np.array(img.convert('L'))
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    val = int(np.median(border))
    if img.mode == 'L':
        return val
    return (val, val, val)


def get_image_array(image_data, threshold=100, invert=False):
    """Convert image to binary array with threshold and invert options"""
    if isinstance(image_data, str):
        if image_data.startswith('data:image'):
            image_data = image_data.split(',')[1]
        img_bytes = base64.b64decode(image_data)
        img = Image.open(io.BytesIO(img_bytes))
    else:
        img = image_data

    img = prepare_image(img).convert('L')
    im_arr = np.array(img)

    # Apply threshold
    im_arr[im_arr < threshold] = 0
    im_arr[im_arr >= threshold] = 255

    # Invert if requested
    if invert:
        im_arr = 255 - im_arr

    # Convert to boolean
    binary_arr = np.array(im_arr, dtype=bool)

    return binary_arr, im_arr


def process_image_labels(image_array):
    """Process image to find connected components and bounding boxes"""
    label_img, num_features = ndimage.label(image_array, structure=[[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    bounding_boxes = ndimage.find_objects(label_img)
    return label_img, num_features, bounding_boxes


def make_separate_img(np_img, box, label):
    """Extract separated character image (exact tight crop)"""
    sub = np.copy(np_img[box[1]:box[3], box[0]:box[2]])
    sub[sub != label] = 0
    sub[sub > 0] = 1
    return sub


def get_click_label(x, y, label_img):
    """Get label ID at clicked coordinates (y -> height=shape[0], x -> width=shape[1])"""
    if 0 <= y < label_img.shape[0] and 0 <= x < label_img.shape[1]:
        return int(label_img[y, x])
    return 0


def numpy_to_base64(np_array):
    """Convert 2D uint8 grayscale numpy array to base64 PNG string"""
    if np_array.dtype != np.uint8:
        np_array = np_array.astype(np.uint8)

    img = Image.fromarray(np_array, 'L')
    buffer = io.BytesIO()
    img.save(buffer, format='PNG')
    img_str = base64.b64encode(buffer.getvalue()).decode()
    return f"data:image/png;base64,{img_str}"


def label_to_base64(label_img):
    """Losslessly encode int32 label map (up to 16,777,215 labels) as 24-bit RGB PNG base64"""
    lbl = np.asarray(label_img, dtype=np.uint32)
    rgb = np.zeros((lbl.shape[0], lbl.shape[1], 3), dtype=np.uint8)
    rgb[:, :, 0] = (lbl >> 16) & 0xFF
    rgb[:, :, 1] = (lbl >> 8) & 0xFF
    rgb[:, :, 2] = lbl & 0xFF
    img = Image.fromarray(rgb, 'RGB')
    buffer = io.BytesIO()
    img.save(buffer, format='PNG')
    img_str = base64.b64encode(buffer.getvalue()).decode()
    return f"data:image/png;base64,{img_str}"


def base64_to_label(base64_str):
    """Decode 24-bit RGB (or legacy 8-bit L) label PNG base64 back to int32 numpy array"""
    if base64_str.startswith('data:image'):
        base64_str = base64_str.split(',')[1]

    img_bytes = base64.b64decode(base64_str)
    img = Image.open(io.BytesIO(img_bytes))
    arr = np.array(img)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        r = arr[:, :, 0].astype(np.int32)
        g = arr[:, :, 1].astype(np.int32)
        b = arr[:, :, 2].astype(np.int32)
        return (r << 16) | (g << 8) | b
    return arr.astype(np.int32)


def base64_to_numpy(base64_str):
    """Convert base64 string to numpy array"""
    if base64_str.startswith('data:image'):
        base64_str = base64_str.split(',')[1]

    img_bytes = base64.b64decode(base64_str)
    img = Image.open(io.BytesIO(img_bytes))
    return np.array(img)


def _lookup_bbox(bboxes_data, label_id):
    """Safely look up bounding box by label_id from serialized dict (or list)."""
    box_data = None
    if isinstance(bboxes_data, dict):
        box_data = bboxes_data.get(str(label_id))
        if box_data is None:
            box_data = bboxes_data.get(label_id)
    elif isinstance(bboxes_data, list) and 1 <= label_id <= len(bboxes_data):
        box_data = bboxes_data[label_id - 1]

    if not isinstance(box_data, dict):
        return None
    return [
        int(box_data['start_1']),
        int(box_data['start_0']),
        int(box_data['stop_1']),
        int(box_data['stop_0']),
    ]


def _attach_urls(items):
    """Attach preview image_url and download_url to copies of font result dicts."""
    enriched = []
    for item in items:
        res = dict(item)
        image_url = (
            "https://raw.githubusercontent.com/luudanmatcuoi-vn/Vietnamese-Font-Finder/main/font_images/"
            + urllib.parse.quote(res["font"].split("\\")[-1])
            + ".jpg?raw=1"
        )
        download_url = res["font"].replace('\\', '/')
        download_url = "https://git.linuxholic.com/boydaihungst/vietnamese-font/src/branch/master/" + download_url
        res['image_url'] = image_url
        res['download_url'] = download_url
        enriched.append(res)
    return enriched


@app.route('/')
def index():
    return render_template('index2.html')


@app.route('/upload', methods=['POST'])
def upload_image():
    try:
        threshold = int(request.form.get('threshold', 100))
        rotate_angle = int(request.form.get('rotate', 0))

        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        # Read and safely normalize uploaded image
        img = prepare_image(Image.open(file.stream))

        if rotate_angle != 0:
            fill = get_border_fillcolor(img)
            img = img.rotate(-rotate_angle, expand=True, fillcolor=fill)

        # Process with threshold (normal)
        image_array, processed_array = get_image_array(img, threshold, False)
        label_img, num_features, bounding_boxes = process_image_labels(image_array)

        # Process with threshold (inverted)
        image_array_invert, processed_array_invert = get_image_array(img, threshold, True)
        label_img_invert, num_features_invert, bounding_boxes_invert = process_image_labels(image_array_invert)

        # Convert to base64 (lossless 24-bit RGB PNG for label maps so >255 labels never overflow)
        processed_b64 = numpy_to_base64(processed_array)
        processed_invert_b64 = numpy_to_base64(processed_array_invert)
        label_b64 = label_to_base64(label_img)
        label_invert_b64 = label_to_base64(label_img_invert)

        def serialize_bounding_boxes(boxes):
            serialized = {}
            for idx, b in enumerate(boxes, start=1):
                if b is not None:
                    serialized[idx] = {
                        'start_0': int(b[0].start),
                        'stop_0': int(b[0].stop),
                        'start_1': int(b[1].start),
                        'stop_1': int(b[1].stop),
                    }
            return serialized

        return jsonify({
            'success': True,
            'processed_image': processed_b64,
            'processed_image_invert': processed_invert_b64,
            'label_image': label_b64,
            'label_image_invert': label_invert_b64,
            'num_features': int(num_features),
            'num_features_invert': int(num_features_invert),
            'bounding_boxes': serialize_bounding_boxes(bounding_boxes),
            'bounding_boxes_invert': serialize_bounding_boxes(bounding_boxes_invert),
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/get_label', methods=['POST'])
def get_label():
    try:
        data = request.json or {}
        x = int(data.get('x'))
        y = int(data.get('y'))
        label_image_b64 = data.get('label_image')

        if not label_image_b64:
            return jsonify({'error': 'Label image not provided'}), 400

        label_img = base64_to_label(label_image_b64)
        label_id = get_click_label(x, y, label_img)

        return jsonify({'label_id': label_id})

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/find_fonts', methods=['POST'])
def find_fonts():
    try:
        data = request.json or {}
        char_mappings = data.get('characters', [])
        label_image_b64 = data.get('label_image')
        bounding_boxes_data = data.get('bounding_boxes', {})
        label_image_invert_b64 = data.get('label_image_invert')
        bounding_boxes_invert_data = data.get('bounding_boxes_invert', {})

        if not char_mappings:
            return jsonify({'error': 'No character mappings provided'}), 400

        if not label_image_b64 and not label_image_invert_b64:
            return jsonify({'error': 'Label image not provided'}), 400

        label_img = base64_to_label(label_image_b64) if label_image_b64 else None
        label_img_invert = base64_to_label(label_image_invert_b64) if label_image_invert_b64 else None

        # Preserve original character case (NO .upper()!) and remove characters outside the 72-char set
        text_result = []
        ignored_characters = []
        for mapping in char_mappings:
            letter = mapping.get('letter', '')
            label_id = int(mapping.get('label_id', 0))
            if not letter or label_id <= 0:
                continue
            if letter not in VALID_CHARACTERS:
                ignored_characters.append(letter)
                continue
            text_result.append({
                'text': letter,
                'id': label_id,
                'isInverted': bool(mapping.get('isInverted', False)),
            })

        if not text_result:
            return jsonify({
                'error': 'No valid supported characters to compare (unsupported characters were removed).',
                'ignored_characters': ignored_characters,
            }), 400

        # Calculate perceptual hash for each valid character using its own Original/Inverted label map
        hashed_results = []
        for t in text_result:
            label_id = t['id']
            use_invert = t['isInverted'] and label_img_invert is not None and bool(bounding_boxes_invert_data)
            active_label_img = label_img_invert if use_invert else label_img
            active_bboxes = bounding_boxes_invert_data if use_invert else bounding_boxes_data

            if active_label_img is None:
                continue

            box = _lookup_bbox(active_bboxes, label_id)
            if box is None:
                continue

            temp_np_img = make_separate_img(active_label_img, box, label_id)
            if temp_np_img.size == 0:
                continue

            char_img = Image.fromarray(temp_np_img.astype(np.uint8) * 255)
            t['hash'] = imagehash.phash(char_img)
            hashed_results.append(t)

        if not hashed_results:
            return jsonify({'error': 'Could not extract valid character regions from label image'}), 400

        # Load cached font database
        try:
            font_data = load_font_database()
        except FileNotFoundError:
            return jsonify({'error': 'Font database not found'}), 500

        # Single-pass comparison computing both normal score and Safe Search (safe_score, safe_chars)
        all_results = []
        for font_name, font_chars in font_data.items():
            score = 0
            safe_score = 0
            safe_chars = 0

            for char_result in hashed_results:
                char_text = char_result['text']
                hex_str = font_chars.get(char_text)
                if hex_str is None:
                    continue
                try:
                    font_hash = imagehash.hex_to_hash(hex_str)
                    dist = abs(font_hash - char_result['hash'])
                except Exception:
                    continue

                score += dist
                if hex_str != ZERO_HASH:
                    safe_score += dist
                    safe_chars += 1

            safe_avg = float(safe_score / safe_chars) if safe_chars > 0 else None
            all_results.append({
                'font': font_name,
                'score': float(score),
                'safe_score': float(safe_score),
                'safe_chars': int(safe_chars),
                'safe_avg': safe_avg,
            })

        # Normal top 25 (lowest total score)
        normal_results = sorted(all_results, key=lambda x: x['score'])[:25]

        # Safe Search top 25 (lowest safe_score / safe_chars; safe_chars == 0 pushed to end)
        safe_results = sorted(
            all_results,
            key=lambda x: (
                0 if x['safe_chars'] > 0 else 1,
                x['safe_avg'] if x['safe_avg'] is not None else float('inf'),
                -x['safe_chars'],
                x['score'],
            ),
        )[:25]

        return jsonify({
            'success': True,
            'fonts': _attach_urls(normal_results),
            'safe_fonts': _attach_urls(safe_results),
            'ignored_characters': ignored_characters,
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True)
