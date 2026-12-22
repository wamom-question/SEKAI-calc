"""SEKAI-calc: プロセカのリザルト画像から判定数を読み取るシンプルな OCR API。

ネネロボ（https://github.com/wamom-question/NENELoBo）のリザルト認識
コアを、判定数＋スコアだけに絞って切り出したもの。曲名・難易度・
プレイヤー名の認識や認証・キューは含まない。

ライセンスは MIT（LICENSE 参照）。使ったらクレジット表記
（SEKAI-calc の名前とリポジトリへのリンク）を入れてもらえると嬉しい。
"""

import base64
import logging
import math
import os
import re
import threading

try:
    import cv2
    import numpy as np
except ImportError:  # テスト等で依存が無い環境でも純粋関数だけ使えるように
    cv2 = None
    np = None

try:
    import pytesseract
except ImportError:
    pytesseract = None

try:
    from flask import Flask, jsonify, request
except ImportError:
    Flask = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("sekai-calc")

# ---------------------------------------------------------------------------
# 定数
# ---------------------------------------------------------------------------

# 前処理パラメータの固定リスト。以前はランダムに振って試していたが、
# 同じ画像で結果が変わるため、ネネロボ本家で実績のある固定10組を
# 順に試して候補を集める方式にした。
FIXED_PREPROCESS_PARAMS = [
    {"threshold": 174, "blur_ksize": 7, "contrast": 1.3, "resize_ratio": 1.5},
    {"threshold": 156, "blur_ksize": 5, "contrast": 1.1, "resize_ratio": 1.5},
    {"threshold": 150, "blur_ksize": 9, "contrast": 1.1, "resize_ratio": 1.3},
    {"threshold": 178, "blur_ksize": 7, "contrast": 1.7, "resize_ratio": 1.5},
    {"threshold": 175, "blur_ksize": 1, "contrast": 1.6, "resize_ratio": 1.3},
    {"threshold": 219, "blur_ksize": 5, "contrast": 1.8, "resize_ratio": 1.1},
    {"threshold": 170, "blur_ksize": 1, "contrast": 1.7, "resize_ratio": 1.1},
    {"threshold": 182, "blur_ksize": 3, "contrast": 1.7, "resize_ratio": 1.1},
    {"threshold": 117, "blur_ksize": 3, "contrast": 0.9, "resize_ratio": 1.1},
    {"threshold": 165, "blur_ksize": 3, "contrast": 1.6, "resize_ratio": 1.0},
]

# 候補選別: これ未満の信頼度しか無い候補は、誤った数値を返すより
# 認識失敗として扱う。ただし複数前処理で同じ値に一致した場合は
# 一致そのものを根拠に採用する。
MIN_CONFIDENCE = 0.5
MIN_CONFIDENCE_AGREED = 0.3

# 固定パラメータ試行の上限。同じ値が2回出たら一致とみなして打ち切る。
MAX_FIXED_ATTEMPTS = 5

MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_MB", "10")) * 1024 * 1024
MAX_PIXELS = 50_000_000

COUNT_KEYS = ("perfect", "great", "good", "bad", "miss")


# ---------------------------------------------------------------------------
# 純粋関数（OCR 依存なし・単体テスト対象）
# ---------------------------------------------------------------------------

def compute_score(values):
    """判定数 [perfect, great, good, bad, miss] からスコアを計算する。"""
    perfect, great, good = values[0], values[1], values[2]
    return math.floor(perfect * 3 + great * 2 + good * 1)


def is_valid_counts(values):
    """候補として受理できる判定数かどうか。

    PERFECT が 0 のものと、GREAT が PERFECT の 1.5 倍以上あるものは
    誤読（桁の読み違い等）の可能性が高いので棄却する。
    """
    if len(values) < 5:
        return False
    perfect, great = values[0], values[1]
    if perfect == 0:
        return False
    if great >= perfect * 1.5:
        return False
    return True


def select_candidate(candidates):
    """候補 [(values, confidence, source)] から判定数を選ぶ。

    同じ値を出した候補の数（前処理を変えても一致した回数）を最優先し、
    次に信頼度の合計で選ぶ。低信頼度しか無い場合は None を返し、
    呼び出し側で認識失敗として扱う。
    戻り値: (values, 平均信頼度, source) か None。
    """
    valid = [c for c in candidates if is_valid_counts(c[0])]
    if not valid:
        return None
    groups = {}
    for values, confidence, source in valid:
        key = tuple(values[:5])
        group = groups.setdefault(
            key, {"count": 0, "conf_sum": 0.0, "best_conf": 0.0,
                  "source": source})
        group["count"] += 1
        group["conf_sum"] += confidence
        if confidence > group["best_conf"]:
            group["best_conf"] = confidence
            group["source"] = source
    key, group = max(
        groups.items(), key=lambda item: (item[1]["count"], item[1]["conf_sum"]))
    threshold = (MIN_CONFIDENCE_AGREED if group["count"] >= 2
                 else MIN_CONFIDENCE)
    if group["best_conf"] < threshold:
        return None
    return list(key), group["conf_sum"] / group["count"], group["source"]


def merge_label_positions(existing, supplement, x_tolerance=40):
    """ラベル位置リストへ、x が重ならない補完位置だけを追加して返す。

    existing / supplement は (x, y, w, h) のリスト。切断プレイヤーの
    薄い PERFECT/MISS ラベルを tesseract が落とした場合に、EasyOCR の
    検出結果で補うために使う。x 順に並べて返す。
    """
    merged = list(existing)
    for pos in supplement:
        if all(abs(pos[0] - kept[0]) > x_tolerance for kept in merged):
            merged.append(pos)
    return sorted(merged, key=lambda p: p[0])


def pair_label_positions(perfect_positions, miss_positions):
    """PERFECT / MISS 位置を x の近さで対にして [(perfect, miss)] を返す。

    単純な zip だと片方だけ欠けたときに以降の対がずれるため、
    x の距離が小さい対から順に確定していく。
    （PERFECT 順に割り当てると、欠けた列の PERFECT が隣の MISS を
    横取りしてしまうため）
    """
    candidates = sorted(
        ((abs(p[0] - m[0]), i, j)
         for i, p in enumerate(perfect_positions)
         for j, m in enumerate(miss_positions)),
        key=lambda item: item[0])
    used_perfect = set()
    used_miss = set()
    pairs = []
    for _distance, i, j in candidates:
        if i in used_perfect or j in used_miss:
            continue
        used_perfect.add(i)
        used_miss.add(j)
        pairs.append((perfect_positions[i], miss_positions[j]))
    return sorted(pairs, key=lambda pair: pair[0][0])


def label_region(perfect_pos, miss_pos):
    """PERFECT/MISS ラベル位置から判定ブロックの切り出し領域を作る。

    戻り値: (x, y, width, height)
    """
    x_perfect, y_perfect = perfect_pos[0], perfect_pos[1]
    y_miss, h_miss = miss_pos[1], miss_pos[3]
    base_length = (y_miss + h_miss) - y_perfect
    square_width = int(base_length * 1.3)
    square_height = int(base_length * 1.2)
    x_label = max(0, x_perfect - int(base_length * 0.1))
    y_label = max(0, y_perfect - int(base_length * 0.1))
    return (x_label, y_label, square_width, square_height)


# ---------------------------------------------------------------------------
# EasyOCR Reader（遅延初期化）
# ---------------------------------------------------------------------------

_reader = None
_reader_lock = threading.Lock()


def get_reader():
    """EasyOCR Reader を初回利用時にだけ初期化して返す。

    import 時にモデルを読み込むと起動が重く、テストも回しにくいため。
    """
    global _reader
    if _reader is None:
        with _reader_lock:
            if _reader is None:
                import easyocr
                _reader = easyocr.Reader(["en"], gpu=False)
    return _reader


# ---------------------------------------------------------------------------
# 画像前処理
# ---------------------------------------------------------------------------

def preprocess_image_for_ocr(image, threshold, blur_ksize, contrast,
                             resize_ratio):
    """判定数字の読み取り用前処理。背景色を白に寄せて二値化する。"""
    img = image.copy()
    if resize_ratio != 1.0:
        img = cv2.resize(img, None, fx=resize_ratio, fy=resize_ratio,
                         interpolation=cv2.INTER_LINEAR)
    hsv_image = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower_bg1 = np.array([100, 20, 90])
    upper_bg1 = np.array([140, 50, 140])
    lower_bg2 = np.array([130, 20, 70])
    upper_bg2 = np.array([180, 50, 120])
    mask_bg1 = cv2.inRange(hsv_image, lower_bg1, upper_bg1)
    mask_bg2 = cv2.inRange(hsv_image, lower_bg2, upper_bg2)
    combined_mask = cv2.bitwise_or(mask_bg1, mask_bg2)
    result = cv2.bitwise_and(img, img, mask=cv2.bitwise_not(combined_mask))
    result[combined_mask != 0] = [255, 255, 255]
    gray_result = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    gray_result = cv2.convertScaleAbs(gray_result, alpha=contrast, beta=0)
    _, thresh = cv2.threshold(gray_result, threshold, 255,
                              cv2.THRESH_BINARY_INV)
    if blur_ksize > 1:
        blurred = cv2.GaussianBlur(thresh, (blur_ksize, blur_ksize), 0)
    else:
        blurred = thresh
    return blurred


def preprocess_image_for_ocr_simple(image):
    """ラベル検出用の簡易前処理（グレースケール＋二値化＋ぼかし）。"""
    gray_result = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray_result, 180, 255, cv2.THRESH_BINARY_INV)
    blurred = cv2.GaussianBlur(thresh, (5, 5), 0)
    return blurred


# ---------------------------------------------------------------------------
# ラベル（PERFECT / MISS）位置の検出
# ---------------------------------------------------------------------------

def _detect_label_positions_tesseract(img):
    """二値化済み画像から tesseract で PERFECT/MISS 位置を探す。"""
    details = pytesseract.image_to_data(
        img, output_type=pytesseract.Output.DICT)
    perfect_text_positions = []
    # 上部の ALL PERFECT バナーをラベルと誤認しないよう先に黒塗りする
    for i, word in enumerate(details["text"]):
        if "ALL" in word.upper():
            if (i + 1 < len(details["text"])
                    and "PERFECT" in details["text"][i + 1].upper()):
                x = details["left"][i]
                y = details["top"][i]
                w = details["width"][i] + details["width"][i + 1]
                h = max(details["height"][i], details["height"][i + 1])
                perfect_text_positions.append((x, y, w, h))
    blackout_img = img.copy()
    for x, y, w, h in perfect_text_positions:
        cv2.rectangle(blackout_img, (x, y), (x + w, y + h), (0, 0, 0), -1)

    details2 = pytesseract.image_to_data(
        blackout_img, output_type=pytesseract.Output.DICT)
    perfect_positions = []
    miss_positions = []
    for i, word in enumerate(details2["text"]):
        pos = (details2["left"][i], details2["top"][i],
               details2["width"][i], details2["height"][i])
        if "PERFECT" in word.upper():
            perfect_positions.append(pos)
        if "MISS" in word.upper():
            miss_positions.append(pos)
    return perfect_positions, miss_positions


def extract_perfect_miss_positions(image):
    """PERFECT/MISS ラベル位置を返す。二段構えで粘る。

    1回目は簡易前処理、見つからなければ固定パラメータで再前処理して
    再試行する。戻り値: (perfect_positions, miss_positions)
    """
    if len(image.shape) == 2:
        preprocessed_img = image.copy()
    else:
        preprocessed_img = preprocess_image_for_ocr_simple(image)
    perfects, misses = _detect_label_positions_tesseract(preprocessed_img)
    if perfects or misses:
        return perfects, misses

    if len(image.shape) == 2:
        return [], []
    for params in FIXED_PREPROCESS_PARAMS:
        try:
            processed = preprocess_image_for_ocr(
                image, params["threshold"], params["blur_ksize"],
                params["contrast"], params["resize_ratio"])
            perfects, misses = _detect_label_positions_tesseract(processed)
            if perfects or misses:
                # resize_ratio 分だけ座標がずれているので元の縮尺へ戻す
                ratio = params["resize_ratio"]
                if ratio != 1.0:
                    perfects = [tuple(int(v / ratio) for v in p)
                                for p in perfects]
                    misses = [tuple(int(v / ratio) for v in p)
                              for p in misses]
                return perfects, misses
        except Exception as e:
            logger.warning("[label retry] 再処理エラー: %s", e)
    return [], []


def blackout_positions(image, positions):
    for x, y, w, h in positions:
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 0, 0), -1)
    return image


def detect_label_positions_easyocr(image):
    """EasyOCR で PERFECT / MISS ラベル位置を検出する補完用。

    切断プレイヤーのラベルは薄表示で tesseract が落とすことがある。
    マルチで領域が5人分に満たないときだけ呼び、欠けた列を補う。
    上部の ALL PERFECT / FULL COMBO バナーを拾わないよう、
    ラベル帯（y が高さの45〜85%）だけを切り出して対象にする。
    戻り値: (perfect_positions, miss_positions)
    """
    perfect_positions = []
    miss_positions = []
    y0 = int(image.shape[0] * 0.45)
    y1 = int(image.shape[0] * 0.85)
    for bbox, text, _conf in get_reader().readtext(image[y0:y1]):
        up = text.upper().strip()
        xs = [p[0] for p in bbox]
        ys = [p[1] + y0 for p in bbox]
        x, y = int(min(xs)), int(min(ys))
        pos = (x, y, int(max(xs)) - x, int(max(ys)) - y)
        if up == "PERFECT":
            perfect_positions.append(pos)
        elif up == "MISS":
            miss_positions.append(pos)
    return perfect_positions, miss_positions


# ---------------------------------------------------------------------------
# 判定カウントの読み取り
# ---------------------------------------------------------------------------

def read_numbers_with_confidence(image, allowlist=None):
    """EasyOCR で数字列と平均信頼度を読む。戻り値: (数値リスト, 平均信頼度)"""
    kwargs = {"detail": 1}
    if allowlist:
        kwargs["allowlist"] = allowlist
    numbers = []
    confidences = []
    for _bbox, text, conf in get_reader().readtext(image, **kwargs):
        digits = re.sub(r"\D", "", text)
        if digits:
            numbers.append(int(digits))
            confidences.append(conf)
    average = sum(confidences) / len(confidences) if confidences else 0.0
    return numbers, average


def _unsharp(image, sigma=3, amount=1.5):
    """アンシャープマスクでぼけを補正する。"""
    blur = cv2.GaussianBlur(image, (0, 0), sigma)
    return cv2.addWeighted(image, 1 + amount, blur, -amount, 0)


def _wiener_deblur(gray, sigma=1.5, K=0.001):
    """ガウスPSFを仮定したWienerデコンボリューション（ぼけ補正）。"""
    rows, cols = gray.shape
    y, x = np.mgrid[-rows // 2:rows // 2, -cols // 2:cols // 2]
    psf = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    psf /= psf.sum()
    H = np.fft.fft2(np.fft.ifftshift(psf))
    G = np.fft.fft2(gray.astype(np.float64))
    F = np.conj(H) / (np.abs(H) ** 2 + K) * G
    out = np.real(np.fft.ifft2(F))
    return np.clip(out, 0, 255).astype(np.uint8)


def _read_counts_candidate(gray, median_ksize):
    """グレースケール画像から数字allowlistで判定カウント候補を読む。

    (値リスト, 平均信頼度) か None。
    """
    denoised = cv2.medianBlur(gray, median_ksize)
    numbers, _average = read_numbers_with_confidence(
        denoised, allowlist="0123456789")
    # 信頼度は先頭5件分だけの平均にしたいので読み直しはせず、
    # read_numbers_with_confidence の平均をそのまま使う
    if len(numbers) < 5:
        return None
    values = numbers[:5]
    if not is_valid_counts(values):
        return None
    return values, _average


def extract_counts_candidates(right_half):
    """複数の前処理で判定カウント候補を集める（重複は信頼度の高い方を残す）。

    低画質・ぼけ画像向けの最終フォールバック。戻り値: [(values, confidence, source)]
    """
    gray = cv2.cvtColor(right_half, cv2.COLOR_BGR2GRAY)
    recipes = [
        (gray, 5),  # 縦筋ノイズ除去（低画質の基本形）
        (gray, 3),
        (cv2.cvtColor(_unsharp(right_half), cv2.COLOR_BGR2GRAY), 5),
        (_wiener_deblur(gray), 5),  # ぼけ補正
    ]
    # 判定数字は薄いゼロ＋明るい実数字の4桁表示。二値化の閾値を振ると
    # 薄いゼロが落ちて実数字だけ読める候補（0021->21）と、ゼロまで
    # 残る候補（0021）の両方が得られる。
    for threshold in (150, 190, 220):
        _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
        recipes.append((binary, 3))
    candidates = {}
    for image, median_ksize in recipes:
        try:
            result = _read_counts_candidate(image, median_ksize)
        except Exception as e:
            logger.warning("[lenient] 候補読み取りで例外: %s", e)
            continue
        if result is None:
            continue
        values, confidence = result
        key = tuple(values)
        if key not in candidates or confidence > candidates[key][1]:
            candidates[key] = (values, confidence, "lenient")
    return list(candidates.values())


def read_player_counts(right_half):
    """1人分の判定ブロック右半分から判定数を読む。

    固定パラメータで候補を集めて選別し、駄目なら低画質フォールバック。
    戻り値: (values か None, デバッグ情報 dict)
    """
    candidates = []
    seen_counts = {}
    all_zero_seen = 0
    debug_info = {"attempts": []}
    for attempt, params in enumerate(
            FIXED_PREPROCESS_PARAMS[:MAX_FIXED_ATTEMPTS]):
        preprocessed = preprocess_image_for_ocr(
            right_half, params["threshold"], params["blur_ksize"],
            params["contrast"], params["resize_ratio"])
        try:
            numbers, confidence = read_numbers_with_confidence(preprocessed)
        except Exception as e:
            logger.warning("[counts] OCR試行で例外 (attempt=%d): %s",
                           attempt, e)
            continue
        debug_info["attempts"].append(
            {"params": params, "numbers": numbers,
             "confidence": round(confidence, 3)})
        if "crop_image_base64" not in debug_info:
            _, crop_buf = cv2.imencode(".png", right_half)
            debug_info["crop_image_base64"] = base64.b64encode(
                crop_buf.tobytes()).decode("utf-8")
            _, pre_buf = cv2.imencode(".png", preprocessed)
            debug_info["preprocessed_image_base64"] = base64.b64encode(
                pre_buf.tobytes()).decode("utf-8")
        if len(numbers) >= 5 and all(v == 0 for v in numbers[:5]):
            all_zero_seen += 1
            continue
        if len(numbers) < 5 or not is_valid_counts(numbers[:5]):
            continue
        values = numbers[:5]
        candidates.append((values, confidence, f"fixed[{attempt}]"))
        seen_counts[tuple(values)] = seen_counts.get(tuple(values), 0) + 1
        if seen_counts[tuple(values)] >= 2:
            break  # 前処理を変えても同じ値＝一致とみなして打ち切る

    selected = select_candidate(candidates)
    if selected is not None:
        values, confidence, source = selected
        debug_info["selected"] = {"source": source,
                                  "confidence": round(confidence, 3)}
        return values, debug_info

    # 最終フォールバック（低画質・ぼけ向け）
    try:
        lenient = extract_counts_candidates(right_half)
    except Exception as e:
        logger.warning("[lenient] フォールバックで例外: %s", e)
        lenient = []
    selected = select_candidate(candidates + lenient)
    if selected is not None:
        values, confidence, source = selected
        debug_info["selected"] = {"source": source,
                                  "confidence": round(confidence, 3)}
        return values, debug_info

    if all_zero_seen >= 2:
        # 切断プレイヤー等で全てゼロ表示の場合はゼロとして返す
        debug_info["selected"] = {"source": "all-zero"}
        return [0, 0, 0, 0, 0], debug_info
    return None, debug_info


# ---------------------------------------------------------------------------
# 画像全体の処理
# ---------------------------------------------------------------------------

def draw_labels(image, regions):
    labeled_image = image.copy()
    for x, y, w, h in regions:
        cv2.rectangle(labeled_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
    return labeled_image


def normalize_image(img):
    """アスペクト比を5:3に中央切り抜きして1800x1080へリサイズする。"""
    h, w = img.shape[:2]
    target_w = int(5 / 3 * h)
    target_h = int(3 / 5 * w)
    if w > target_w:
        x_start = (w - target_w) // 2
        img = img[:, x_start:x_start + target_w]
        w = target_w
    if h > target_h:
        y_start = (h - target_h) // 2
        img = img[y_start:y_start + target_h, :]
        h = target_h
    return cv2.resize(img, (1800, 1080), interpolation=cv2.INTER_AREA)


def find_label_regions(img):
    """判定ブロックの切り出し領域リストを x 順で返す。"""
    processed_img = img.copy()
    all_perfect_positions = []
    all_miss_positions = []
    for _ in range(5):
        perfect_positions, miss_positions = extract_perfect_miss_positions(
            processed_img)
        all_perfect_positions.extend(perfect_positions)
        all_miss_positions.extend(miss_positions)
        if perfect_positions and miss_positions:
            break
        if not perfect_positions and not miss_positions:
            break
        processed_img = blackout_positions(processed_img, perfect_positions)
        processed_img = blackout_positions(processed_img, miss_positions)

    label_pairs = pair_label_positions(
        all_perfect_positions, all_miss_positions)
    # マルチなのに5人分に満たない場合、切断プレイヤーの薄いラベルを
    # tesseract が落とした可能性があるため EasyOCR で補完する
    if 2 <= len(label_pairs) < 5:
        try:
            extra_perfect, extra_miss = detect_label_positions_easyocr(img)
            merged_perfect = merge_label_positions(
                all_perfect_positions, extra_perfect)
            merged_miss = merge_label_positions(
                all_miss_positions, extra_miss)
            supplemented = pair_label_positions(merged_perfect, merged_miss)
            if len(supplemented) > len(label_pairs):
                logger.info("ラベル領域を EasyOCR で補完: %d -> %d",
                            len(label_pairs), len(supplemented))
                label_pairs = supplemented
        except Exception as e:
            logger.warning("ラベル領域の補完に失敗: %s", e)

    regions = [label_region(perfect_pos, miss_pos)
               for perfect_pos, miss_pos in label_pairs]
    regions.sort(key=lambda r: r[0])
    return regions[:5]


def process_image(img, debug=False):
    """リザルト画像（BGR）から判定数を読み取り、レスポンス dict を返す。"""
    img = normalize_image(img)
    regions = find_label_regions(img)
    logger.info("生成されたラベル領域数: %d", len(regions))

    results = []
    summary_lines = []
    for index, region in enumerate(regions):
        player_number = index + 1
        x_label, y_label, square_width, square_height = region
        crop = img[y_label:y_label + square_height,
                   x_label:x_label + square_width]
        if crop.size == 0:
            results.append({"player": player_number,
                            "error": "スコア認識に失敗"})
            summary_lines.append(
                f"Player_{player_number}: 状態=スコア認識に失敗")
            continue
        half = crop.shape[1] // 2
        right_half = crop[:, half:crop.shape[1]]
        values, debug_info = read_player_counts(right_half)
        if values is None:
            entry = {"player": player_number, "error": "スコア認識に失敗"}
            if debug:
                entry["debug"] = debug_info
            results.append(entry)
            summary_lines.append(
                f"Player_{player_number}: 状態=スコア認識に失敗")
            continue
        entry = {"player": player_number}
        for key, value in zip(COUNT_KEYS, values):
            entry[key] = value
        entry["score"] = compute_score(values)
        if debug:
            entry["debug"] = debug_info
        results.append(entry)
        summary_lines.append(
            f"Player_{player_number}: 状態=正常 \n-# "
            f"PERFECT={values[0]}, GREAT={values[1]}, GOOD={values[2]}, "
            f"BAD={values[3]}, MISS={values[4]}, スコア={entry['score']}")

    response = {"results": results}
    if debug and regions:
        labeled_image = draw_labels(img, regions)
        _, encoded_img = cv2.imencode(".png", labeled_image)
        response["debug_image_base64"] = base64.b64encode(
            encoded_img.tobytes()).decode("utf-8")
        response["debug_summary"] = "\n".join(summary_lines)
    return response


# ---------------------------------------------------------------------------
# Flask アプリ
# ---------------------------------------------------------------------------

app = Flask(__name__) if Flask is not None else None

if app is not None:

    @app.route("/", methods=["GET"])
    def index():
        return jsonify({
            "service": "SEKAI-calc",
            "endpoints": {
                "GET /healthz": "疎通確認",
                "POST /ocr": "リザルト画像の認識（multipart: image、debug=1可）",
            },
        })

    @app.route("/healthz", methods=["GET"])
    def healthz():
        return jsonify({"status": "ok"})

    @app.route("/ocr", methods=["POST"])
    def ocr_endpoint():
        if "image" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400
        file = request.files["image"]
        debug = (request.form.get("debug", request.args.get("debug", "0"))
                 == "1")
        raw = file.stream.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            return jsonify({
                "error": f"File too large. Maximum size is "
                         f"{MAX_UPLOAD_BYTES // (1024 * 1024)}MB."
            }), 413
        data = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            return jsonify({"error": "Could not decode the image."}), 400
        if img.shape[0] * img.shape[1] > MAX_PIXELS:
            return jsonify({"error": "Image dimensions too large."}), 413
        try:
            return jsonify(process_image(img, debug=debug))
        except Exception as e:
            logger.exception("OCR処理で例外")
            return jsonify({"error": f"OCR failed: {e}"}), 500


if __name__ == "__main__":
    if app is None:
        raise SystemExit("Flask がインストールされていません")
    port = int(os.environ.get("PORT", "5000"))
    host = os.environ.get("HOST", "0.0.0.0")
    app.run(host=host, port=port)
