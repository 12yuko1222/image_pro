import cv2
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Lung Segmentation", layout="wide")
st.title("Lung Region Segmentation in Chest X-ray Images")


def show(images):
    """Show a row of images. images = list of (image, caption)."""
    cols = st.columns(len(images))
    for col, (im, caption) in zip(cols, images):
        col.image(im, caption=caption)


# ==================================================
# Sidebar sliders
# ==================================================
file = st.sidebar.file_uploader("Upload chest X-ray", type=["jpg", "jpeg", "png"])

st.sidebar.header("Stage 2: Enhancement")
enh_choice = st.sidebar.selectbox("Use in next stages",
                                  ["Contrast stretching", "Gamma", "Logarithmic", "Negative", "None"])
gamma = st.sidebar.slider("Gamma", 0.2, 3.0, 1.0, 0.05)
low, high = st.sidebar.slider("Gray-level slicing range", 0, 255, (100, 180))

st.sidebar.header("Stage 3: Filters")
denoise_name = st.sidebar.selectbox("Noise reduction", ["Gaussian", "Mean", "Median", "None"])
ksize = st.sidebar.slider("Kernel size (Mean / Median)", 3, 15, 5, 2)
sigma = st.sidebar.slider("Sigma (Gaussian)", 0.5, 5.0, 1.5, 0.1)
sharpen_name = st.sidebar.selectbox("Sharpening", ["None", "Laplacian", "Unsharp masking", "High-boost"])
k = st.sidebar.slider("k (Unsharp masking)", 0.5, 3.0, 1.0, 0.1)
A = st.sidebar.slider("A (High-boost)", 1.0, 3.0, 2.0, 0.1)

st.sidebar.header("Stage 4: Edges")
edge_choice = st.sidebar.selectbox("Edge result for the final dashboard",
                                   ["Sobel", "Laplacian", "LoG"])
log_sigma = st.sidebar.slider("LoG sigma", 0.5, 4.0, 1.5, 0.5)

st.sidebar.header("Stage 5: Thresholding")
method = st.sidebar.selectbox("Method", ["Otsu", "Global", "Adaptive"])
thr = st.sidebar.slider("Global threshold value", 0, 255, 100)
block = st.sidebar.slider("Adaptive block size", 3, 101, 35, 2)
C = st.sidebar.slider("Adaptive C", -10, 20, 5)
invert = st.sidebar.checkbox("Invert (lungs are dark)", True)

st.sidebar.header("Stage 6: Morphology")
compare_k = st.sidebar.selectbox("Structuring element size (comparison)", [3, 5, 7, 9, 11], index=0)
open_k = st.sidebar.slider("Opening size", 1, 25, 5, 2)
close_k = st.sidebar.slider("Closing size", 1, 51, 15, 2)

st.sidebar.header("Stage 7: Segmentation")
conn = st.sidebar.radio("Connectivity", [4, 8], index=1, horizontal=True)
min_area = st.sidebar.slider("Minimum region area (% of image)", 0.5, 10.0, 2.0, 0.5)
remove_border = st.sidebar.checkbox("Ignore regions touching top/left/right border", True)
margin = st.sidebar.slider("Cut image margins (% from top and sides)", 0, 25, 12)
auto_erode = st.sidebar.checkbox("Automatic erosion if a lung is missing", True)
n_erode = st.sidebar.slider("Erosion steps to separate joined lungs", 0, 15, 0)

st.sidebar.header("Stage 8: Colour")
alpha = st.sidebar.slider("Overlay transparency", 0.0, 1.0, 0.45, 0.05)
show_boundary = st.sidebar.checkbox("Show boundaries", True)

# ==================================================
# Stage 1: Read the image
# ==================================================
if file is None:
    st.info("Upload a chest X-ray (JPG, JPEG or PNG) from the sidebar.")
    st.stop()

data = np.frombuffer(file.getvalue(), np.uint8)
img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)      # grayscale
if img is None:
    st.error("This file is not a valid image. Please upload a JPG, JPEG or PNG file.")
    st.stop()

original_shape = img.shape
img = cv2.resize(img, (512, 512))                    # sampling

# ==================================================
# Stage 2: Enhancement
# ==================================================
negative = 255 - img

c = 255 / np.log(1 + max(int(np.max(img)), 1))
log_img = np.clip(c * np.log(1 + img.astype(np.float32)), 0, 255).astype(np.uint8)

gamma_img = np.array(255 * ((img / 255) ** gamma), dtype=np.uint8)

r_min, r_max = int(np.min(img)), int(np.max(img))
if r_max > r_min:
    stretched = (((img.astype(np.float32) - r_min) / (r_max - r_min)) * 255).astype(np.uint8)
else:
    stretched = img.copy()

sliced = np.where((img >= low) & (img <= high), 255, 0).astype(np.uint8)

if enh_choice == "Contrast stretching":
    enhanced = stretched
elif enh_choice == "Gamma":
    enhanced = gamma_img
elif enh_choice == "Logarithmic":
    enhanced = log_img
elif enh_choice == "Negative":
    enhanced = negative
else:
    enhanced = img

# ==================================================
# Stage 3: Filters
# ==================================================
mean_img = cv2.blur(enhanced, (ksize, ksize))
gauss_img = cv2.GaussianBlur(enhanced, (0, 0), sigma)
median_img = cv2.medianBlur(enhanced, ksize)

lap_kernel = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], np.float32)
lap = cv2.filter2D(enhanced.astype(np.float32), -1, lap_kernel)
lap_sharp = np.clip(enhanced + lap, 0, 255).astype(np.uint8)

blurred = cv2.GaussianBlur(enhanced, (5, 5), 1.0).astype(np.float32)
detail = enhanced.astype(np.float32) - blurred
unsharp = np.clip(enhanced + k * detail, 0, 255).astype(np.uint8)
highboost = np.clip(A * enhanced - blurred, 0, 255).astype(np.uint8)

if denoise_name == "Mean":
    denoised = mean_img
elif denoise_name == "Gaussian":
    denoised = gauss_img
elif denoise_name == "Median":
    denoised = median_img
else:
    denoised = enhanced.copy()

# sharpening is applied on the denoised image
if sharpen_name == "Laplacian":
    lap2 = cv2.filter2D(denoised.astype(np.float32), -1, lap_kernel)
    filtered = np.clip(denoised + lap2, 0, 255).astype(np.uint8)
elif sharpen_name == "Unsharp masking":
    b2 = cv2.GaussianBlur(denoised, (5, 5), 1.0).astype(np.float32)
    filtered = np.clip(denoised + k * (denoised.astype(np.float32) - b2), 0, 255).astype(np.uint8)
elif sharpen_name == "High-boost":
    b2 = cv2.GaussianBlur(denoised, (5, 5), 1.0).astype(np.float32)
    filtered = np.clip(A * denoised - b2, 0, 255).astype(np.uint8)
else:
    filtered = denoised

# ==================================================
# Stage 4: Edge detection
# ==================================================
def to_display(x):
    m = np.max(x)
    return np.uint8(255 * x / m) if m > 0 else np.zeros(x.shape, np.uint8)


sx = cv2.Sobel(filtered, cv2.CV_64F, 1, 0, ksize=3)
sy = cv2.Sobel(filtered, cv2.CV_64F, 0, 1, ksize=3)
sobel = to_display(np.sqrt(sx ** 2 + sy ** 2))




laplacian = to_display(np.abs(cv2.Laplacian(filtered, cv2.CV_64F)))
log_edges = to_display(np.abs(cv2.Laplacian(cv2.GaussianBlur(filtered, (0, 0), log_sigma), cv2.CV_64F)))

edges = {"Sobel": sobel, "Laplacian": laplacian, "LoG": log_edges}

# ==================================================
# Stage 5: Thresholding
# ==================================================
ttype = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY

_, th_global = cv2.threshold(filtered, thr, 255, ttype)
otsu_value, th_otsu = cv2.threshold(filtered, 0, 255, ttype + cv2.THRESH_OTSU)
th_adapt = cv2.adaptiveThreshold(filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, ttype, block, C)

if method == "Otsu":
    binary, used_thr = th_otsu, otsu_value
elif method == "Global":
    binary, used_thr = th_global, thr
else:
    binary, used_thr = th_adapt, None

# ==================================================
# Stage 6: Morphology
# ==================================================
kernel_c = np.ones((compare_k, compare_k), np.uint8)
eroded = cv2.erode(binary, kernel_c, iterations=1)
dilated = cv2.dilate(binary, kernel_c, iterations=1)
opened_c = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_c)
closed_c = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_c)

opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((open_k, open_k), np.uint8))
refined = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))

# ==================================================
# Stage 7: Lung segmentation with connected components
# ==================================================
kernel3 = np.ones((3, 3), np.uint8)
h, w = refined.shape

# Region of interest (array slicing): set the outer margins to black.
# This cuts the thin links between the lungs and the dark background.
m = int(margin / 100 * w)
roi = np.zeros_like(refined)
roi[m:h, m:w - m] = refined[m:h, m:w - m]


def find_lungs(steps, relaxed=False):
    """Erode, label the regions, keep the biggest one on each side, then grow it back."""
    work = cv2.erode(roi, kernel3, iterations=steps) if steps > 0 else roi
    num, labels = cv2.connectedComponents(work, connectivity=conn)

    regions = []
    for i in range(1, num):
        region = labels == i
        area = int(np.sum(region))
        if area < (min_area / 100) * h * w:
            continue                                              # too small, ignore
        ys, xs = np.where(region)
        # "border" = the edge of the region of interest (bottom edge is allowed)
        touches = ys.min() <= m + steps or xs.min() <= m + steps or xs.max() >= w - 1 - m - steps
        side = "Right lung" if xs.mean() < w / 2 else "Left lung"  # right lung appears on the LEFT
        # a lung is near the middle of the image and narrower than half of it
        central = (0.15 * w < xs.mean() < 0.85 * w and 0.2 * h < ys.mean() < 0.8 * h
                   and xs.max() - xs.min() < 0.5 * w)
        regions.append({"id": i, "area": area, "side": side, "touches": touches, "central": central})

    # keep the biggest valid region on EACH side (not just the biggest in the image)
    best = {}
    for r in regions:
        if remove_border and r["touches"] and not (relaxed and r["central"]):
            continue
        if r["side"] not in best or r["area"] > best[r["side"]]["area"]:
            best[r["side"]] = r

    masks = []
    for side in ("Right lung", "Left lung"):
        mask = np.zeros_like(refined)
        if side in best:
            mask[labels == best[side]["id"]] = 255
            if steps > 0:   # grow the lung back (dilation) but stay inside the refined mask
                mask = cv2.bitwise_and(cv2.dilate(mask, kernel3, iterations=steps), roi)
        masks.append(mask)
    return regions, best, masks[0], masks[1]


# try the chosen erosion first; if a lung is missing, try stronger erosion
result = find_lungs(n_erode)
used_erode = n_erode
if auto_erode:
    for steps in range(n_erode + 1, 21):
        if len(result[1]) == 2:
            break
        trial = find_lungs(steps)
        if len(trial[1]) > len(result[1]):
            result, used_erode = trial, steps

# still missing a lung (large lungs reach the edges): accept central regions that touch the edge
if auto_erode and len(result[1]) < 2:
    for steps in range(n_erode, 21):
        trial = find_lungs(steps, relaxed=True)
        if len(trial[1]) > len(result[1]):
            result, used_erode = trial, steps
        if len(result[1]) == 2:
            break

regions, best, right_mask, left_mask = result
lungs = cv2.bitwise_or(right_mask, left_mask)

# table that explains every decision
rows = []
for r in sorted(regions, key=lambda r: r["area"], reverse=True)[:10]:
    if best.get(r["side"]) is r:
        decision = "SELECTED as " + r["side"]
    elif remove_border and r["touches"]:
        decision = "Rejected: touches the border"
    else:
        decision = "Not selected: a bigger region exists on this side"
    rows.append({"Region": r["id"], "Side in image": "left half" if r["side"] == "Right lung" else "right half",
                 "Area (% of image)": round(100 * r["area"] / (h * w), 1), "Decision": decision})

# ==================================================
# Stage 8: Colour overlay  (right lung = blue, left lung = green)
# ==================================================
BLUE, GREEN = (30, 110, 255), (40, 190, 90)

color = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
tint = color.copy()
tint[right_mask > 0] = BLUE
tint[left_mask > 0] = GREEN
overlay = cv2.addWeighted(tint, alpha, color, 1 - alpha, 0)

if show_boundary:   # boundary = dilation - erosion
    boundary = cv2.subtract(cv2.dilate(lungs, kernel3), cv2.erode(lungs, kernel3))
    overlay[boundary > 0] = (255, 220, 0)

colored_mask = np.zeros_like(color)
colored_mask[right_mask > 0] = BLUE
colored_mask[left_mask > 0] = GREEN

# areas
right_area = cv2.countNonZero(right_mask)
left_area = cv2.countNonZero(left_mask)
total_area = right_area + left_area
percent = 100 * total_area / lungs.size

# ==================================================
# Show results (one tab per stage)
# ==================================================
tabs = st.tabs(["1 Input", "2 Enhancement", "3 Filters", "4 Edges",
                "5 Threshold", "6 Morphology", "7 Segmentation", "8 Colour & Results"])

with tabs[0]:
    st.header("Stage 1: Image Input")
    c1, c2 = st.columns([2, 1])
    c1.image(img, caption="Original image (grayscale, resized to 512 x 512)")
    c2.metric("Original size", f"{original_shape[1]} x {original_shape[0]} px")
    c2.metric("Intensity range", f"{int(img.min())} - {int(img.max())}")
    c2.metric("Mean intensity", f"{img.mean():.1f}")

with tabs[1]:
    st.header("Stage 2: Enhancement")
    show([(img, "Original"), (negative, "Negative"), (log_img, "Logarithmic")])
    show([(gamma_img, f"Gamma ({gamma})"), (stretched, "Contrast stretching"),
          (sliced, f"Gray-level slicing ({low}-{high})")])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3))
    ax[0].hist(img.ravel(), bins=256, range=(0, 256))
    ax[0].set_title("Histogram of the original")
    ax[1].hist(enhanced.ravel(), bins=256, range=(0, 256))
    ax[1].set_title(f"Histogram after: {enh_choice}")
    st.pyplot(fig)
    plt.close(fig)

with tabs[2]:
    st.header("Stage 3: Noise Reduction and Spatial Filtering")
    show([(mean_img, f"Mean ({ksize}x{ksize})"), (gauss_img, f"Gaussian (sigma {sigma})"),
          (median_img, f"Median ({ksize}x{ksize})")])
    show([(lap_sharp, "Laplacian sharpening"), (unsharp, f"Unsharp masking (k={k})"),
          (highboost, f"High-boost (A={A})")])
    st.subheader("Selected filtering used in the next stages")
    show([(enhanced, "Input (after Stage 2)"), (filtered, f"{denoise_name} + {sharpen_name}")])

with tabs[3]:
    st.header("Stage 4: Edge Detection")
    show([(sobel, "Sobel") ])
    show([(laplacian, "Laplacian"), (log_edges, f"Laplacian of Gaussian (sigma {log_sigma})")])

with tabs[4]:
    st.header("Stage 5: Thresholding")
    show([(th_global, f"Global ({thr})"), (th_otsu, f"Otsu ({otsu_value:.0f})"),
          (th_adapt, f"Adaptive (block {block}, C {C})")])
    st.success(f"Method used in the next stages: {method}")
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.hist(filtered.ravel(), bins=256, range=(0, 256))
    if used_thr is not None:
        ax.axvline(used_thr, color="red", linestyle="--", label=f"Threshold = {used_thr:.0f}")
        ax.legend()
    ax.set_xlabel("Pixel intensity")
    st.pyplot(fig)
    plt.close(fig)

with tabs[5]:
    st.header("Stage 6: Morphological Processing")
    st.write(f"Structuring element {compare_k}x{compare_k}:")
    show([(binary, "Binary image"), (eroded, "Erosion"), (dilated, "Dilation")])
    show([(opened_c, "Opening"), (closed_c, "Closing")])
    st.subheader("Refinement used in the segmentation")
    show([(binary, "Binary image"), (refined, f"Opening {open_k}x{open_k} then Closing {close_k}x{close_k}")])

with tabs[6]:
    st.header("Stage 7: Lung Region Segmentation")
    show([(refined, "Refined mask"), (lungs, "Final binary lung mask")])
    show([(right_mask, "Right lung mask"), (left_mask, "Left lung mask")])

    if total_area == 0:
        st.error("No lung region was found. Try: turning Invert on/off, another threshold method, "
                 "a smaller Opening size, or turning off the border rule.")
    elif right_area == 0 or left_area == 0:
        st.warning("Only one lung was found. Try: more 'Erosion steps' to separate joined lungs, "
                   "a smaller Closing size, or a lower minimum area.")
    else:
        st.success("Both lungs were detected. Check the result visually.")

    st.write(f"Erosion steps used: {used_erode}")
    st.subheader("Why each region was kept or rejected")
    if rows:
        st.table(rows)

with tabs[7]:
    st.header("Stage 8: Colour Visualization and Results")
    st.write("🟦 **Blue** = right lung (left side of the image)   |   🟩 **Green** = left lung (right side of the image)")
    if total_area == 0:
        st.error("No lung region was found, so there is nothing to colour. Check the mask in tabs 5 and 6.")
    elif right_area == 0 or left_area == 0:
        st.warning("Only one lung was found, so only one is coloured.")
    st.image(overlay, caption="Coloured lung segmentation")
    show([(img, "1. Original"), (enhanced, f"2. Enhanced ({enh_choice})"),
          (edges[edge_choice], f"3. Edges ({edge_choice})"), (binary, f"4. Threshold ({method})")])
    show([(refined, "5. Morphological result"), (lungs, "6. Final binary mask"),
          (colored_mask, "Coloured mask"), (overlay, "7. Final coloured segmentation")])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total area", f"{total_area:,} px")
    m2.metric("Right lung", f"{right_area:,} px" if right_area else "not found")
    m3.metric("Left lung", f"{left_area:,} px" if left_area else "not found")
    m4.metric("Share of image", f"{percent:.1f} %")
