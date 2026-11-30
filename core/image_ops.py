import cv2
import numpy as np


# ==============================================================================
# 0. GÖRÜNTÜ KALİTE & İSTATİSTİK METRİKLERİ
# ==============================================================================
def compute_image_metrics(img_bgr):
    """Görüntünün parlaklık, kontrast, keskinlik (Laplacian varyansı) ve entropisini hesaplar."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    hist_norm = hist / (hist.sum() + 1e-7)
    entropy = float(-np.sum(hist_norm[hist_norm > 0] * np.log2(hist_norm[hist_norm > 0])))

    return {
        "brightness": brightness,
        "contrast": contrast,
        "sharpness": sharpness,
        "entropy": entropy,
    }


def to_grayscale_bgr(img_bgr):
    """Gri tonlamaya çevirir (gösterim için 3 kanallı BGR döner)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


# ==============================================================================
# 1. BULANIKLAŞTIRMA & GÜRÜLTÜ GİDERME (Gaussian, Median, Bilateral)
# ==============================================================================
def apply_blur(img_bgr, method="Gaussian Blur", ksize=5, sigma_color=75, sigma_space=75):
    k = ksize if ksize % 2 == 1 else ksize + 1
    k = max(3, k)
    if method == "Gaussian Blur":
        return cv2.GaussianBlur(img_bgr, (k, k), 0)
    elif method == "Median Blur":
        return cv2.medianBlur(img_bgr, k)
    elif method == "Bilateral Filter":
        return cv2.bilateralFilter(img_bgr, d=k, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    return img_bgr.copy()


def compare_all_blurs(img_bgr, ksize=5):
    """Tüm bulanıklaştırma yöntemlerini yan yana döndürür."""
    return {
        "Orijinal": img_bgr.copy(),
        f"Gaussian Blur ({ksize}x{ksize})": apply_blur(img_bgr, "Gaussian Blur", ksize),
        f"Median Blur ({ksize})": apply_blur(img_bgr, "Median Blur", ksize),
        f"Bilateral Filter ({ksize})": apply_blur(img_bgr, "Bilateral Filter", ksize),
    }


# ==============================================================================
# 2. HİSTOGRAM & KONTRAST İYİLEŞTİRME (CLAHE, Hist Eq, Unsharp Masking)
# ==============================================================================
def apply_clahe_lab(img_bgr, clip_limit=2.0, tile_size=8):
    """LAB renk uzayında sadece L (parlaklık) kanalına CLAHE uygular; renkleri bozmaz."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def apply_hist_equalization(img_bgr):
    """YCrCb uzayında klasik global histogram eşitleme uygular."""
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def apply_unsharp_mask(img_bgr, strength=1.5, ksize=5):
    """Orijinal görüntü ile Gaussian bulanık halinin ağırlıklı farkıyla kenarları keskinleştirir."""
    k = ksize if ksize % 2 == 1 else ksize + 1
    blurred = cv2.GaussianBlur(img_bgr, (k, k), 0)
    return cv2.addWeighted(img_bgr, 1.0 + strength, blurred, -strength, 0)


def compare_enhancements(img_bgr, clip_limit=2.0, unsharp_strength=1.5):
    """Orijinal, Gray, Klasik Eşitleme, CLAHE ve Unsharp kıyaslaması."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray_eq = cv2.equalizeHist(gray)
    clahe_gray = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8)).apply(gray)
    return {
        "Orijinal (RGB)": img_bgr.copy(),
        "Gri Tonlama": cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
        "Klasik Hist. Eşitleme": cv2.cvtColor(gray_eq, cv2.COLOR_GRAY2BGR),
        f"CLAHE Gri (clip={clip_limit})": cv2.cvtColor(clahe_gray, cv2.COLOR_GRAY2BGR),
        "CLAHE LAB (Renkli)": apply_clahe_lab(img_bgr, clip_limit=clip_limit),
        f"Unsharp Masking ({unsharp_strength})": apply_unsharp_mask(img_bgr, strength=unsharp_strength),
    }


# ==============================================================================
# 3. GÖRÜNTÜ EŞİKLEME (THRESHOLDING — 7 YÖNTEM)
# ==============================================================================
def apply_threshold(img_bgr, method="Binary", thresh_val=127, block_size=11, c_val=2):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    b = block_size if block_size % 2 == 1 else block_size + 1
    b = max(3, b)

    if method == "Binary":
        _, res = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)
    elif method == "Binary INV":
        _, res = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY_INV)
    elif method == "Trunc":
        _, res = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_TRUNC)
    elif method == "ToZero":
        _, res = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_TOZERO)
    elif method == "Otsu":
        _, res = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif method == "Adaptive Mean":
        res = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, b, c_val)
    elif method == "Adaptive Gaussian":
        res = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, b, c_val)
    else:
        res = gray
    return cv2.cvtColor(res, cv2.COLOR_GRAY2BGR)


def compare_all_thresholds(img_bgr, thresh_val=127, block_size=11):
    """7 eşikleme yöntemini yan yana döndürür."""
    methods = ["Binary", "Binary INV", "Trunc", "ToZero", "Otsu", "Adaptive Mean", "Adaptive Gaussian"]
    out = {"Orijinal": img_bgr.copy()}
    for m in methods:
        out[m] = apply_threshold(img_bgr, m, thresh_val, block_size)
    return out


# ==============================================================================
# 4. MORFOLOJİK İŞLEMLER (Erosion, Dilation, Opening, Closing, Combo, Gradient)
# ==============================================================================
def apply_morphology(img_bgr, method="Opening (Açma)", ksize=3, iterations=1):
    k = ksize if ksize % 2 == 1 else ksize + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))

    if method == "Erosion (Aşındırma)":
        return cv2.erode(img_bgr, kernel, iterations=iterations)
    elif method == "Dilation (Yayma)":
        return cv2.dilate(img_bgr, kernel, iterations=iterations)
    elif method == "Opening (Açma)":
        return cv2.morphologyEx(img_bgr, cv2.MORPH_OPEN, kernel, iterations=iterations)
    elif method == "Closing (Kapama)":
        return cv2.morphologyEx(img_bgr, cv2.MORPH_CLOSE, kernel, iterations=iterations)
    elif method == "Opening + Closing":
        opened = cv2.morphologyEx(img_bgr, cv2.MORPH_OPEN, kernel, iterations=iterations)
        return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=iterations)
    elif method == "Morphological Gradient":
        return cv2.morphologyEx(img_bgr, cv2.MORPH_GRADIENT, kernel, iterations=iterations)
    return img_bgr.copy()


def compare_all_morphology(img_bgr, ksize=3, iterations=1):
    """Tüm morfolojik operatörleri yan yana döndürür."""
    methods = [
        "Erosion (Aşındırma)",
        "Dilation (Yayma)",
        "Opening (Açma)",
        "Closing (Kapama)",
        "Opening + Closing",
        "Morphological Gradient",
    ]
    out = {"Orijinal": img_bgr.copy()}
    for m in methods:
        out[m] = apply_morphology(img_bgr, m, ksize, iterations)
    return out


# ==============================================================================
# 5. KENAR ALGILAMA & GRADYANLAR (Sobel, Sobel+Thresh, Scharr, Laplacian, Canny)
# ==============================================================================
def apply_edge_detection(img_bgr, method="Canny", low_t=50, high_t=150):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    if method == "Sobel X":
        res = cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3))
    elif method == "Sobel Y":
        res = cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3))
    elif method == "Sobel X + Y":
        sx = cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3))
        sy = cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3))
        res = cv2.addWeighted(sx, 0.5, sy, 0.5, 0)
    elif method == "Sobel X+Y + Threshold":
        sx = cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3))
        sy = cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3))
        comb = cv2.addWeighted(sx, 0.5, sy, 0.5, 0)
        _, res = cv2.threshold(comb, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif method == "Scharr X":
        res = cv2.convertScaleAbs(cv2.Scharr(gray, cv2.CV_64F, 1, 0))
    elif method == "Scharr Y":
        res = cv2.convertScaleAbs(cv2.Scharr(gray, cv2.CV_64F, 0, 1))
    elif method == "Scharr X + Y":
        sx = cv2.convertScaleAbs(cv2.Scharr(gray, cv2.CV_64F, 1, 0))
        sy = cv2.convertScaleAbs(cv2.Scharr(gray, cv2.CV_64F, 0, 1))
        res = cv2.addWeighted(sx, 0.5, sy, 0.5, 0)
    elif method == "Laplacian":
        res = cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_64F))
    elif method == "Canny":
        res = cv2.Canny(gray, low_t, high_t)
    else:
        res = gray
    return cv2.cvtColor(res, cv2.COLOR_GRAY2BGR)


def compare_all_edges(img_bgr, low_t=50, high_t=150):
    """Tüm kenar/gradyan yöntemlerini (EK.3 Sobel+Threshold dahil) yan yana döndürür."""
    methods = [
        "Sobel X",
        "Sobel Y",
        "Sobel X + Y",
        "Sobel X+Y + Threshold",
        "Scharr X",
        "Scharr Y",
        "Laplacian",
        "Canny",
    ]
    out = {"Orijinal": img_bgr.copy()}
    for m in methods:
        out[m] = apply_edge_detection(img_bgr, m, low_t, high_t)
    return out


# ==============================================================================
# 6. İLERİ SEVİYE SEGMENTASYON (Kontur, K-Means, Mean-Shift, Watershed)
# ==============================================================================
def compare_contours(img_bgr):
    """Orijinal, Threshold, External, Internal ve All Contours."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, hierarchy = cv2.findContours(thresh, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

    ext_canvas = np.zeros_like(img_bgr)
    int_canvas = np.zeros_like(img_bgr)
    all_canvas = img_bgr.copy()

    if hierarchy is not None:
        for i, cnt in enumerate(contours):
            if hierarchy[0][i][3] == -1:
                cv2.drawContours(ext_canvas, [cnt], -1, (255, 255, 255), -1)
            else:
                cv2.drawContours(int_canvas, [cnt], -1, (255, 255, 255), -1)
            cv2.drawContours(all_canvas, [cnt], -1, (0, 255, 0), 2)

    return {
        "1. Orijinal": img_bgr.copy(),
        "2. Otsu Threshold": cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR),
        "3. External (Dış)": ext_canvas,
        "4. Internal (İç)": int_canvas,
        "5. All Contours": all_canvas,
    }


def apply_kmeans(img_bgr, k=4):
    data = np.float32(img_bgr.reshape((-1, 3)))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(data, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    centers = np.uint8(centers)
    return centers[labels.flatten()].reshape(img_bgr.shape)


def apply_mean_shift(img_bgr, sp=15, sr=35):
    """Mean-Shift renk/uzay yumuşatma."""
    return cv2.pyrMeanShiftFiltering(img_bgr, sp=sp, sr=sr)


def run_watershed_pipeline(img_bgr, k=4):
    """K-Means, Mean-Shift, Canny, Markerlar ve Watershed Final Sonuç."""
    kmeans_img = apply_kmeans(img_bgr, k=k)
    meanshift_img = apply_mean_shift(img_bgr)
    canny_img = apply_edge_detection(meanshift_img, "Canny", 50, 150)

    gray = cv2.cvtColor(meanshift_img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist_transform, 0.4 * (dist_transform.max() + 1e-6), 255, 0)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)

    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    marker_vis = cv2.applyColorMap(
        cv2.normalize(markers, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
        cv2.COLORMAP_JET,
    )

    ws_out = img_bgr.copy()
    markers_ws = cv2.watershed(ws_out, markers.copy())
    ws_out[markers_ws == -1] = [0, 0, 255]

    return {
        "1. Orijinal": img_bgr.copy(),
        f"2. K-Means (K={k})": kmeans_img,
        "3. Mean-Shift Yumuşatma": meanshift_img,
        "4. Canny Kenarları": canny_img,
        "5. Watershed Markerlar": marker_vis,
        "6. Watershed Final": ws_out,
    }


# ==============================================================================
# 7. 6 ADIMLI KLASİK İYİLEŞTİRME HATTI (PIPELINE)
# ==============================================================================
def run_classic_pipeline(img_bgr):
    """
    Orijinal -> Gri Tonlama -> Unsharp Masking -> CLAHE -> Gaussian Blur -> Otsu Binary -> Opening+Closing
    """
    step1_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    step2_unsharp = cv2.addWeighted(step1_gray, 1.8, cv2.GaussianBlur(step1_gray, (5, 5), 0), -0.8, 0)
    step3_clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(step2_unsharp)
    step4_blur = cv2.GaussianBlur(step3_clahe, (3, 3), 0)
    _, step5_bin = cv2.threshold(step4_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    step6_morph = cv2.morphologyEx(
        cv2.morphologyEx(step5_bin, cv2.MORPH_OPEN, kernel),
        cv2.MORPH_CLOSE,
        kernel,
    )

    return {
        "0. Orijinal ROI": img_bgr.copy(),
        "1. Gri Tonlama": cv2.cvtColor(step1_gray, cv2.COLOR_GRAY2BGR),
        "2. Unsharp Masking": cv2.cvtColor(step2_unsharp, cv2.COLOR_GRAY2BGR),
        "3. CLAHE": cv2.cvtColor(step3_clahe, cv2.COLOR_GRAY2BGR),
        "4. Gaussian Blur": cv2.cvtColor(step4_blur, cv2.COLOR_GRAY2BGR),
        "5. Otsu Binary": cv2.cvtColor(step5_bin, cv2.COLOR_GRAY2BGR),
        "6. Opening + Closing": cv2.cvtColor(step6_morph, cv2.COLOR_GRAY2BGR),
    }


# ==============================================================================
# 8. SIFT + FLANN + HOMOGRAFİ
# ==============================================================================
def apply_sift_homography(query_bgr, scene_bgr, ratio=0.75):
    """SIFT + FLANN ile eşleştirme yapar ve yeterli nokta varsa Homografi kutusunu çizer."""
    q_gray = cv2.cvtColor(query_bgr, cv2.COLOR_BGR2GRAY)
    s_gray = cv2.cvtColor(scene_bgr, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(q_gray, None)
    kp2, des2 = sift.detectAndCompute(s_gray, None)

    scene_drawn = scene_bgr.copy()
    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        return scene_drawn, 0, False

    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
    matches = flann.knnMatch(des1, des2, k=2)
    good = [m for m, n in matches if m.distance < ratio * n.distance]

    homography_ok = False
    if len(good) >= 8:
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        M, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        if M is not None:
            h, w = q_gray.shape
            pts = np.float32([[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]]).reshape(-1, 1, 2)
            dst = cv2.perspectiveTransform(pts, M)
            cv2.polylines(scene_drawn, [np.int32(dst)], True, (0, 255, 255), 3, cv2.LINE_AA)
            homography_ok = True

    vis = cv2.drawMatches(
        query_bgr, kp1, scene_drawn, kp2, good[:35], None,
        matchColor=(0, 255, 0), singlePointColor=(255, 0, 0),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    return vis, len(good), homography_ok


# ==============================================================================
# 9. KLASİK HSV RENK + KONTUR TABANLI LEVHA TESPİTİ
# ==============================================================================
def detect_sign_classic_hsv(img_bgr):
    """Klasik Görüntü İşleme ile Kırmızı/Mavi trafik levhası adaylarını tespit eder."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    r1 = cv2.inRange(hsv, np.array([0, 70, 50]), np.array([10, 255, 255]))
    r2 = cv2.inRange(hsv, np.array([165, 70, 50]), np.array([180, 255, 255]))
    blue = cv2.inRange(hsv, np.array([100, 80, 50]), np.array([130, 255, 255]))
    mask = cv2.bitwise_or(cv2.bitwise_or(r1, r2), blue)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = img_bgr.copy()
    crops = []
    min_area = (img_bgr.shape[0] * img_bgr.shape[1]) * 0.015

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / float(h + 1e-5)
        if 0.6 <= aspect <= 1.6:
            cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
            crops.append(img_bgr[y:y + h, x:x + w])

    return out, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), crops


def detect_sign_classic_hsv_with_boxes(img_bgr):
    """
    Gerçek yol fotoğraflarında birden fazla trafik levhasını (Kırmızı/Mavi) tespit eder;
    her adayın (x, y, w, h) koordinatını ve kırpılmış görüntüsünü birlikte döndürür.
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    r1 = cv2.inRange(hsv, np.array([0, 70, 50]), np.array([10, 255, 255]))
    r2 = cv2.inRange(hsv, np.array([165, 70, 50]), np.array([180, 255, 255]))
    blue = cv2.inRange(hsv, np.array([100, 80, 50]), np.array([130, 255, 255]))
    mask = cv2.bitwise_or(cv2.bitwise_or(r1, r2), blue)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = img_bgr.copy()
    detections = []
    min_area = (img_bgr.shape[0] * img_bgr.shape[1]) * 0.005

    # Soldan sağa sıralı tespit
    valid_boxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / float(h + 1e-5)
        if 0.55 <= aspect <= 1.75:
            valid_boxes.append((x, y, w, h, area))

    valid_boxes.sort(key=lambda b: b[0])
    for idx, (x, y, w, h, _) in enumerate(valid_boxes, start=1):
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(out, f"#{idx}", (x, max(18, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        detections.append({"box": (x, y, w, h), "crop": img_bgr[y:y + h, x:x + w]})

    return out, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), detections


# ==============================================================================
# 10. ÖZEL UYGULAMA: SANATSAL DÖNÜŞÜM — KARAKALEM ÇİZİM
# ==============================================================================
def apply_pencil_sketch(img_bgr, blur_ksize=21):
    """Fotoğrafı Karakalem Çizime dönüştürür (Color Dodge yöntemi)."""
    k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    inv = 255 - gray
    blur = cv2.GaussianBlur(inv, (k, k), 0)
    sketch = cv2.divide(gray, 255 - blur, scale=256.0)
    return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)


# ==============================================================================
# 11. ÇEVRESEL BOZULMA SİMÜLATÖRÜ (YZ KÖPRÜSÜ İÇİN)
# ==============================================================================
def simulate_degradation(img_bgr, mode="Yok (Temiz)"):
    if mode == "Zifiri Karanlık (-%75)":
        return np.clip(img_bgr.astype(np.float32) * 0.25, 0, 255).astype(np.uint8)
    elif mode == "Tuz & Biber Gürültüsü (%15)":
        out = img_bgr.copy()
        rnd = np.random.rand(*out.shape[:2])
        out[rnd < 0.075] = 0
        out[rnd > 0.925] = 255
        return out
    elif mode == "Ağır Gaussian Gürültü":
        noise = np.random.normal(0, 30, img_bgr.shape)
        return np.clip(img_bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    elif mode == "Yoğun Sis (%65)":
        fog = np.full_like(img_bgr, 215)
        return cv2.addWeighted(img_bgr, 0.35, fog, 0.65, 0)
    elif mode == "Hareket Bulanıklığı":
        k = np.zeros((7, 7), dtype=np.float32)
        k[3, :] = 1.0 / 7.0
        return cv2.filter2D(img_bgr, -1, k)
    elif mode == "Aşırı Parlama (Far)":
        return np.clip(img_bgr.astype(np.float32) * 1.8 + 60, 0, 255).astype(np.uint8)
    return img_bgr.copy()