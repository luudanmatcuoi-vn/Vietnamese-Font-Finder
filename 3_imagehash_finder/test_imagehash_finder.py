import io
import json
import os
import re
import sys
import unittest
from unittest.mock import patch

import imagehash
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

FONT_PATH = os.path.join(BASE_DIR, "Inconsolata-Bold.ttf")
TIMESI_PATH = r"C:\Windows\Fonts\timesi.ttf"


def _load_notebook_function(ipynb_path, func_name):
    """Extract and exec a function definition from a Jupyter notebook."""
    with open(ipynb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    source = ""
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            source += "\n" + "".join(cell.get("source", []))
    # Extract only the target function block
    pattern = rf"(def {func_name}\b[\s\S]*?)(?=\n[a-zA-Z_#]|\Z)"
    m = re.search(pattern, source)
    if not m:
        raise AssertionError(f"Function {func_name} not found in {ipynb_path}")
    ns = {"np": np}
    exec(m.group(1), ns)
    return ns[func_name]


class TestImageHashFinder(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Crop bug 2.1 & 2.2: make_font_image.py
    # ------------------------------------------------------------------
    def test_2_1_make_font_image_crop_threshold_100_keep_grayscale(self):
        """
        Crop in make_font_image.py must find bounding box using threshold >= 100
        (0px missing vs threshold 100) while preserving anti-aliased grayscale (0..255)
        pixels inside the crop for phash.
        """
        import make_font_image

        font_size, _ = make_font_image.finding_font_size(30, FONT_PATH, "o", finding=True)
        font = ImageFont.truetype(FONT_PATH, font_size)

        for ch in ["a", "g", "k", "h", "c", "?", "ư", "đ"]:
            _, actual_hash = make_font_image.finding_font_size(font_size, FONT_PATH, ch, finding=False)

            # Build exact expected reference: large margin, threshold >= 100 for bbox, keep grayscale
            ref_img = Image.new("L", (1000, max(font_size * 5, 400)))
            ImageDraw.Draw(ref_img).text((200, 200), ch, 255, font=font)
            ref_arr = np.asarray(ref_img)
            ys, xs = np.where(ref_arr >= 100)
            self.assertGreater(len(xs), 0)
            expected_box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
            expected_crop = ref_img.crop(expected_box)
            # Confirm grayscale anti-aliasing exists in expected crop
            crop_arr = np.asarray(expected_crop)
            self.assertTrue(
                np.any((crop_arr > 0) & (crop_arr < 255)),
                f"Expected anti-aliased grayscale pixels in reference crop for '{ch}'",
            )
            expected_hash = str(imagehash.phash(expected_crop))
            self.assertEqual(
                actual_hash,
                expected_hash,
                f"Crop/pHash mismatch for '{ch}' (expected {expected_hash}, got {actual_hash})",
            )

    def test_2_2_make_font_image_no_left_top_clipping_italic(self):
        """
        Italic glyphs with negative left-bearing (e.g., Times New Roman Italic 'f', 'j')
        must NOT be clipped at x=0 or y=0 when rendered in make_font_image.py.
        """
        if not os.path.exists(TIMESI_PATH):
            self.skipTest("timesi.ttf not available on this machine")

        import make_font_image

        font_size, _ = make_font_image.finding_font_size(30, TIMESI_PATH, "o", finding=True)
        font = ImageFont.truetype(TIMESI_PATH, font_size)

        for ch in ["f", "j"]:
            _, actual_hash = make_font_image.finding_font_size(font_size, TIMESI_PATH, ch, finding=False)
            ref_img = Image.new("L", (1000, max(font_size * 5, 400)))
            ImageDraw.Draw(ref_img).text((200, 200), ch, 255, font=font)
            ref_arr = np.asarray(ref_img)
            ys, xs = np.where(ref_arr >= 100)
            # Ensure reference itself wasn't clipped
            self.assertGreater(int(xs.min()), 0)
            self.assertGreater(int(ys.min()), 0)
            expected_crop = ref_img.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
            expected_hash = str(imagehash.phash(expected_crop))
            self.assertEqual(
                actual_hash,
                expected_hash,
                f"Italic '{ch}' was clipped or cropped inconsistently!",
            )

    # ------------------------------------------------------------------
    # 2. Crop bug 2.3: m_detect_font.py, Font_Detect.ipynb, Vietnamese_Font_Finder.ipynb
    # ------------------------------------------------------------------
    def test_2_3_cli_and_notebooks_exact_crop_no_extra_2px_and_uint8_255(self):
        """
        make_seperate_img in m_detect_font.py, Font_Detect.ipynb, and Vietnamese_Font_Finder.ipynb
        must crop exact tight bbox (0 extra px on right/bottom) and return uint8 {0, 255}.
        """
        # Build synthetic label image with a 15(w) x 20(h) foreground block at x=[10..25), y=[12..32)
        label_img = np.zeros((60, 60), dtype=np.int32)
        label_img[12:32, 10:25] = 7
        label_img[15:20, 26:30] = 8  # neighboring label to test isolation
        bboxes = ndimage.find_objects(label_img)
        bb = bboxes[6]  # label 7
        box = [bb[1].start, bb[0].start, bb[1].stop, bb[0].stop]

        # Test m_detect_font.py
        import m_detect_font

        funcs = [
            ("m_detect_font.py", m_detect_font.make_seperate_img),
            (
                "Font_Detect.ipynb",
                _load_notebook_function(os.path.join(BASE_DIR, "Font_Detect.ipynb"), "make_seperate_img"),
            ),
            (
                "Vietnamese_Font_Finder.ipynb",
                _load_notebook_function(
                    os.path.join(BASE_DIR, "Vietnamese_Font_Finder.ipynb"), "make_seperate_img"
                ),
            ),
        ]

        for name, fn in funcs:
            out = fn(label_img, box, 7)
            self.assertEqual(
                out.shape,
                (20, 15),
                f"{name}: expected exact crop shape (20, 15), got {out.shape} (extra/missing px!)",
            )
            self.assertEqual(out.dtype, np.uint8, f"{name}: expected uint8 dtype, got {out.dtype}")
            self.assertEqual(set(np.unique(out).tolist()), {255}, f"{name}: expected 255 foreground")
            pil_img = Image.fromarray(out)
            self.assertEqual(pil_img.mode, "L", f"{name}: PIL image mode should be 'L', got {pil_img.mode}")

        # Verify multi-label merge still works in Vietnamese_Font_Finder.ipynb
        vn_fn = funcs[2][1]
        merged_box = [10, 12, 30, 32]
        out_multi = vn_fn(label_img, merged_box, [7, 8])
        self.assertEqual(out_multi.shape, (20, 20))
        self.assertEqual(out_multi.dtype, np.uint8)
        self.assertEqual(set(np.unique(out_multi).tolist()), {0, 255})

    # ------------------------------------------------------------------
    # 3. Case sensitivity bug in flask_app.py (.upper())
    # ------------------------------------------------------------------
    def test_case_sensitivity_lowercase_not_forced_to_uppercase(self):
        """
        Verify flask_app.py /find_fonts compares lowercase letters ('g', 'k', 'h', 'c')
        against lowercase keys in font_hash.json, NOT uppercase keys ('G', 'K', 'H', 'C').
        """
        import flask_app

        font = ImageFont.truetype(FONT_PATH, 58)

        # Render lowercase 'g' on black background
        canvas = Image.new("L", (120, 120), 0)
        ImageDraw.Draw(canvas).text((30, 20), "g", 255, font=font)
        buf = io.BytesIO()
        canvas.save(buf, format="PNG")
        buf.seek(0)

        # Compute exact hashes for lowercase 'g' and uppercase 'G'
        bin_arr, _ = flask_app.get_image_array(canvas, threshold=100, invert=False)
        lbl, n_feat, bboxes = flask_app.process_image_labels(bin_arr)
        self.assertEqual(n_feat, 1)
        bb = bboxes[0]
        box = [bb[1].start, bb[0].start, bb[1].stop, bb[0].stop]
        g_crop = flask_app.make_separate_img(lbl, box, 1)
        lower_g_hash = str(imagehash.phash(Image.fromarray(g_crop.astype(np.uint8) * 255)))

        # Distinct hash for uppercase 'G'
        canvas_u = Image.new("L", (120, 120), 0)
        ImageDraw.Draw(canvas_u).text((30, 20), "G", 255, font=font)
        bin_u, _ = flask_app.get_image_array(canvas_u, threshold=100, invert=False)
        lbl_u, _, bboxes_u = flask_app.process_image_labels(bin_u)
        bb_u = bboxes_u[0]
        u_crop = flask_app.make_separate_img(
            lbl_u, [bb_u[1].start, bb_u[0].start, bb_u[1].stop, bb_u[0].stop], 1
        )
        upper_g_hash = str(imagehash.phash(Image.fromarray(u_crop.astype(np.uint8) * 255)))
        self.assertNotEqual(lower_g_hash, upper_g_hash)

        # Mock DB:
        # - LowerMatchFont has exact lowercase 'g', but wrong uppercase 'G'
        # - UpperMatchFont has wrong lowercase 'g', but exact uppercase 'G'
        mock_db = {
            "folder\\LowerMatchFont.ttf": {"g": lower_g_hash, "G": "ffffffffffffffff"},
            "folder\\UpperMatchFont.ttf": {"g": "ffffffffffffffff", "G": lower_g_hash},
        }

        client = flask_app.app.test_client()
        upload_resp = client.post(
            "/upload",
            data={"file": (buf, "test_g.png"), "threshold": "100", "rotate": "0"},
            content_type="multipart/form-data",
        )
        self.assertEqual(upload_resp.status_code, 200)
        up_data = upload_resp.get_json()

        with patch.object(flask_app, "load_font_database", return_value=mock_db, create=True):
            # Also patch open in case old flask_app doesn't have load_font_database yet
            orig_open = open

            def fake_open(path, *args, **kwargs):
                if str(path).endswith("font_hash.json"):
                    return io.StringIO(json.dumps(mock_db))
                return orig_open(path, *args, **kwargs)

            with patch("builtins.open", side_effect=fake_open):
                find_resp = client.post(
                    "/find_fonts",
                    json={
                        "characters": [{"label_id": 1, "letter": "g", "isInverted": False}],
                        "label_image": up_data["label_image"],
                        "bounding_boxes": up_data["bounding_boxes"],
                    },
                )
        self.assertEqual(find_resp.status_code, 200)
        res = find_resp.get_json()
        self.assertEqual(
            res["fonts"][0]["font"],
            "folder\\LowerMatchFont.ttf",
            f"Expected LowerMatchFont to rank #1 for lowercase 'g', got: {res['fonts']}",
        )
        self.assertEqual(res["fonts"][0]["score"], 0.0)

    # ------------------------------------------------------------------
    # 4. Pixel pointing: portrait y >= width, landscape edge, and >255 labels
    # ------------------------------------------------------------------
    def test_pixel_pointing_portrait_landscape_and_over_255_labels(self):
        import flask_app

        # 4a. Portrait image (height=400, width=200): label at y=350 (> width 200!)
        portrait = np.zeros((400, 200), dtype=np.uint8)
        portrait[340:370, 80:120] = 255
        buf = io.BytesIO()
        Image.fromarray(portrait, "L").save(buf, format="PNG")
        buf.seek(0)

        client = flask_app.app.test_client()
        up = client.post(
            "/upload",
            data={"file": (buf, "portrait.png"), "threshold": "100", "rotate": "0"},
            content_type="multipart/form-data",
        ).get_json()

        click_resp = client.post(
            "/get_label",
            json={"x": 100, "y": 350, "label_image": up["label_image"]},
        )
        self.assertEqual(click_resp.status_code, 200)
        self.assertEqual(
            click_resp.get_json()["label_id"],
            1,
            "Portrait click at y=350 (> width=200) failed to return label_id=1!",
        )

        # 4b. Landscape image (height=100, width=300): out-of-bounds y=100 must return 0, not crash 500
        landscape = np.zeros((100, 300), dtype=np.uint8)
        landscape[10:20, 10:20] = 255
        buf_l = io.BytesIO()
        Image.fromarray(landscape, "L").save(buf_l, format="PNG")
        buf_l.seek(0)
        up_l = client.post(
            "/upload",
            data={"file": (buf_l, "landscape.png"), "threshold": "100", "rotate": "0"},
            content_type="multipart/form-data",
        ).get_json()
        oob_resp = client.post(
            "/get_label",
            json={"x": 15, "y": 100, "label_image": up_l["label_image"]},
        )
        self.assertEqual(oob_resp.status_code, 200, "Out-of-bounds y==height crashed /get_label!")
        self.assertEqual(oob_resp.get_json()["label_id"], 0)

        # 4c. Over 255 connected components (320 isolated 2x2 squares -> test label 256 & 300)
        grid = np.zeros((200, 200), dtype=np.uint8)
        coords = []
        for row in range(16):
            for col in range(20):
                y0, x0 = 5 + row * 10, 5 + col * 9
                grid[y0 : y0 + 3, x0 : x0 + 3] = 255
                coords.append((x0 + 1, y0 + 1))
        buf_g = io.BytesIO()
        Image.fromarray(grid, "L").save(buf_g, format="PNG")
        buf_g.seek(0)
        up_g = client.post(
            "/upload",
            data={"file": (buf_g, "grid320.png"), "threshold": "100", "rotate": "0"},
            content_type="multipart/form-data",
        ).get_json()
        self.assertEqual(up_g["num_features"], 320)

        # Click component #256 (index 255) and #300 (index 299)
        x256, y256 = coords[255]
        r256 = client.post("/get_label", json={"x": x256, "y": y256, "label_image": up_g["label_image"]})
        self.assertEqual(r256.get_json()["label_id"], 256, "Label 256 overflowed uint8 to 0!")

        x300, y300 = coords[299]
        r300 = client.post("/get_label", json={"x": x300, "y": y300, "label_image": up_g["label_image"]})
        self.assertEqual(r300.get_json()["label_id"], 300, "Label 300 overflowed uint8!")

    # ------------------------------------------------------------------
    # 5. Unsupported characters (>72 set) removed + Safe Search dual lists
    # ------------------------------------------------------------------
    def test_unsupported_chars_removed_and_safe_search_dual_lists(self):
        import flask_app

        font = ImageFont.truetype(FONT_PATH, 58)
        canvas = Image.new("L", (240, 120), 0)
        ImageDraw.Draw(canvas).text((20, 20), "a", 255, font=font)
        ImageDraw.Draw(canvas).text((120, 20), "g", 255, font=font)
        buf = io.BytesIO()
        canvas.save(buf, format="PNG")
        buf.seek(0)

        client = flask_app.app.test_client()
        up = client.post(
            "/upload",
            data={"file": (buf, "ag.png"), "threshold": "100", "rotate": "0"},
            content_type="multipart/form-data",
        ).get_json()

        # Compute exact hashes for label 1 ('a') and label 2 ('g')
        bin_arr, _ = flask_app.get_image_array(canvas, threshold=100, invert=False)
        lbl, n_feat, bboxes = flask_app.process_image_labels(bin_arr)
        self.assertEqual(n_feat, 2)
        hashes = {}
        for lid, ch in [(1, "a"), (2, "g")]:
            bb = bboxes[lid - 1]
            c = flask_app.make_separate_img(lbl, [bb[1].start, bb[0].start, bb[1].stop, bb[0].stop], lid)
            hashes[ch] = str(imagehash.phash(Image.fromarray(c.astype(np.uint8) * 255)))

        # Flip 10 bits of hash_a and hash_g for FontB
        def flip_bits(hex_h, n_bits):
            h = imagehash.hex_to_hash(hex_h)
            arr = h.hash.copy().flatten()
            arr[:n_bits] = ~arr[:n_bits]
            return str(imagehash.ImageHash(arr.reshape(h.hash.shape)))

        mock_db = {
            # FontA: exact 'a' (dist 0), but 'g' is garbage "0000000000000000" (adds ~30 to score, ignored by safe_score)
            "dir\\FontA_SafeBest.ttf": {"a": hashes["a"], "g": "0000000000000000"},
            # FontB: both valid with dist 8 + 8 = 16 -> beats FontA on normal score, loses on safe_avg (8.0 vs 0.0)
            "dir\\FontB_NormalBest.ttf": {"a": flip_bits(hashes["a"], 8), "g": flip_bits(hashes["g"], 8)},
            # FontC: all garbage -> safe_chars = 0 -> must be ranked last in safe_fonts
            "dir\\FontC_AllZero.ttf": {"a": "0000000000000000", "g": "0000000000000000"},
        }

        with patch.object(flask_app, "load_font_database", return_value=mock_db, create=True):
            # 5a. Only unsupported characters ('ă', '!') -> must return 400 error (not score 0.0!)
            bad_resp = client.post(
                "/find_fonts",
                json={
                    "characters": [
                        {"label_id": 1, "letter": "ă", "isInverted": False},
                        {"label_id": 2, "letter": "!", "isInverted": False},
                    ],
                    "label_image": up["label_image"],
                    "bounding_boxes": up["bounding_boxes"],
                },
            )
            self.assertEqual(bad_resp.status_code, 400)

            # 5b. Mix of valid ('a', 'g') + unsupported ('ă') -> 'ă' removed, dual lists returned in 1 ping
            ok_resp = client.post(
                "/find_fonts",
                json={
                    "characters": [
                        {"label_id": 1, "letter": "a", "isInverted": False},
                        {"label_id": 2, "letter": "g", "isInverted": False},
                        {"label_id": 1, "letter": "ă", "isInverted": False},
                    ],
                    "label_image": up["label_image"],
                    "bounding_boxes": up["bounding_boxes"],
                },
            )
            self.assertEqual(ok_resp.status_code, 200)
            data = ok_resp.get_json()
            self.assertIn("fonts", data)
            self.assertIn("safe_fonts", data)
            # Normal ranking: FontB (score=16) beats FontA (score > 16 due to zero hash)
            self.assertEqual(data["fonts"][0]["font"], "dir\\FontB_NormalBest.ttf")
            self.assertEqual(data["fonts"][0]["safe_chars"], 2)
            # Safe ranking: FontA (safe_score=0, safe_chars=1 -> avg 0.0) beats FontB (16/2 = 8.0), FontC (0 chars) is last
            self.assertEqual(data["safe_fonts"][0]["font"], "dir\\FontA_SafeBest.ttf")
            self.assertEqual(data["safe_fonts"][0]["safe_score"], 0.0)
            self.assertEqual(data["safe_fonts"][0]["safe_chars"], 1)
            self.assertEqual(data["safe_fonts"][-1]["font"], "dir\\FontC_AllZero.ttf")
            self.assertEqual(data["safe_fonts"][-1]["safe_chars"], 0)

    # ------------------------------------------------------------------
    # 6. Safety fixes & JS client checks
    # ------------------------------------------------------------------
    def test_safety_rgba_palette_rotation_and_tab_mixing(self):
        import flask_app

        client = flask_app.app.test_client()

        # 6a. Palette 'P' PNG with rotation must not crash
        p_img = Image.new("P", (80, 80), 0)
        p_img.putpalette([0, 0, 0, 255, 255, 255] + [0] * 762)
        ImageDraw.Draw(p_img).rectangle([20, 20, 60, 60], fill=1)
        buf_p = io.BytesIO()
        p_img.save(buf_p, format="PNG")
        buf_p.seek(0)
        r_p = client.post(
            "/upload",
            data={"file": (buf_p, "pal.png"), "threshold": "100", "rotate": "15"},
            content_type="multipart/form-data",
        )
        self.assertEqual(r_p.status_code, 200)

        # 6b. RGBA PNG with transparent background + black text must preserve text (not all-black)
        rgba = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
        ImageDraw.Draw(rgba).rectangle([30, 30, 70, 70], fill=(0, 0, 0, 255))
        bin_inv, _ = flask_app.get_image_array(rgba, threshold=100, invert=True)
        self.assertTrue(np.any(bin_inv), "Black text on transparent RGBA was lost!")
        self.assertFalse(np.all(bin_inv), "Transparent RGBA merged with black text!")

        # 6c. Mixing Original and Inverted characters + out-of-range stale label_id
        font = ImageFont.truetype(FONT_PATH, 58)
        canvas = Image.new("L", (240, 120), 0)
        ImageDraw.Draw(canvas).text((20, 20), "a", 255, font=font)
        # Right half: white rectangle with black 'g' inside (so 'g' is foreground only in Inverted!)
        ImageDraw.Draw(canvas).rectangle([120, 5, 235, 115], fill=255)
        ImageDraw.Draw(canvas).text((145, 20), "g", 0, font=font)
        buf_mix = io.BytesIO()
        canvas.save(buf_mix, format="PNG")
        buf_mix.seek(0)
        up_mix = client.post(
            "/upload",
            data={"file": (buf_mix, "mix.png"), "threshold": "100", "rotate": "0"},
            content_type="multipart/form-data",
        ).get_json()

        # Find label of 'a' in Original and 'g' in Inverted via /get_label
        # Pick any foreground pixel inside 'a' (left) and 'g' (right)
        orig_lbl = flask_app.base64_to_label(up_mix["label_image"])
        inv_lbl = flask_app.base64_to_label(up_mix["label_image_invert"])
        a_id = int(orig_lbl[20:100, 15:90].max())
        # In inverted image, background is label 1 (around outside); 'g' inside white box is a distinct label > 1
        g_ids = np.unique(inv_lbl[20:100, 135:220])
        g_id = int([x for x in g_ids if x > 0][0])

        mock_db = {"dir\\MixFont.ttf": {"a": "0123456789abcdef", "g": "fedcba9876543210"}}
        with patch.object(flask_app, "load_font_database", return_value=mock_db):
            r_mix = client.post(
                "/find_fonts",
                json={
                    "characters": [
                        {"label_id": 999999, "letter": "a", "isInverted": False},  # invalid stale id
                        {"label_id": a_id, "letter": "a", "isInverted": False},
                        {"label_id": g_id, "letter": "g", "isInverted": True},
                    ],
                    "label_image": up_mix["label_image"],
                    "bounding_boxes": up_mix["bounding_boxes"],
                    "label_image_invert": up_mix["label_image_invert"],
                    "bounding_boxes_invert": up_mix["bounding_boxes_invert"],
                },
            )
        self.assertEqual(r_mix.status_code, 200)
        mix_data = r_mix.get_json()
        self.assertEqual(mix_data["fonts"][0]["safe_chars"], 2)

    def test_real_font_hash_database_end_to_end(self):
        """End-to-end test against real 12,218-font font_hash.json (single ping returns 25 fonts + 25 safe_fonts)."""
        import flask_app

        font = ImageFont.truetype(FONT_PATH, 58)
        canvas = Image.new("L", (260, 120), 0)
        ImageDraw.Draw(canvas).text((15, 20), "g", 255, font=font)
        ImageDraw.Draw(canvas).text((120, 20), "ư", 255, font=font)
        buf = io.BytesIO()
        canvas.save(buf, format="PNG")
        buf.seek(0)

        client = flask_app.app.test_client()
        up = client.post(
            "/upload",
            data={"file": (buf, "real_db.png"), "threshold": "100", "rotate": "0"},
            content_type="multipart/form-data",
        ).get_json()
        resp = client.post(
            "/find_fonts",
            json={
                "characters": [
                    {"label_id": 1, "letter": "g", "isInverted": False},
                    {"label_id": 2, "letter": "ư", "isInverted": False},
                    {"label_id": 1, "letter": "ă", "isInverted": False},  # unsupported -> filtered out
                ],
                "label_image": up["label_image"],
                "bounding_boxes": up["bounding_boxes"],
                "label_image_invert": up["label_image_invert"],
                "bounding_boxes_invert": up["bounding_boxes_invert"],
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(len(data["fonts"]), 25)
        self.assertEqual(len(data["safe_fonts"]), 25)
        self.assertEqual(data["ignored_characters"], ["ă"])
        # Verify safe_fonts are sorted by safe_avg ascending (for safe_chars > 0)
        safe_avgs = [x["safe_avg"] for x in data["safe_fonts"] if x["safe_chars"] > 0]
        self.assertEqual(safe_avgs, sorted(safe_avgs))

    def test_js_client_index2_fixes(self):
        html_path = os.path.join(BASE_DIR, "templates", "index2.html")
        with open(html_path, "r", encoding="utf-8") as f:
            html = f.read()

        self.assertIn("Math.floor", html, "JS click handler must use Math.floor instead of Math.round")
        self.assertNotIn("Math.round((e.clientX", html, "JS click handler still uses Math.round!")
        self.assertNotIn("transform: scale(1.02)", html, "Hover scale(1.02) clips 1% borders and drifts clicks!")
        self.assertIn("safeSearch", html, "Safe Search checkbox missing in index2.html!")
        self.assertIn("safe_fonts", html, "JS must consume safe_fonts from single /find_fonts response!")
        self.assertIn("oninput=", html, "Character inputs should update via oninput instead of onchange!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
