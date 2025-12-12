import os
import re
import numpy as np
import tensorflow as tf
import streamlit as st
from PIL import Image

# ---------------------------
# Streamlit App Configuration
# ---------------------------
st.set_page_config(
    page_title="MASON",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------
# Masonry Logo
# ---------------------------
LOGO_PATH = r"C:\Users\teymo\OneDrive\Desktop\dataset\masonry_logo.png"
if os.path.exists(LOGO_PATH):
    logo = Image.open(LOGO_PATH)
    st.image(logo, width=100, caption="MASON Logo")

# ---------------------------
# App Title and Description
# ---------------------------
st.title("🏗️ MASON")
st.markdown(
    "Generate masonry structural layouts by selecting CMU thickness, grid dimensions, and entering material properties (f'm and fy)."
)

# ---------------------------
# Constant Guide Image
# ---------------------------
GUIDE_IMAGE_PATH = r"C:\Users\teymo\OneDrive\Desktop\Proposal\guide image.png"
if os.path.exists(GUIDE_IMAGE_PATH):
    st.sidebar.image(
        Image.open(GUIDE_IMAGE_PATH),
        caption="How to use this app",
        use_column_width=True
    )

# ---------------------------
# Paths
# ---------------------------
ARCH_DIR = r"C:\Users\teymo\OneDrive\Desktop\dataset\New folder\Full Arch"
CHECKPOINT_DIR = r"C:\Users\teymo\M1DATA3"

# ---------------------------
# Helper: Parse filename parameters
# ---------------------------
def parse_filename(fname: str):
    pattern = r"fm(\d+)fy(\d+)cmu(\d+)dim([0-9X]+)"
    m = re.search(pattern, fname)
    if not m:
        return None
    return {"filename": fname,
            "cmu": int(m.group(3)),
            "dims_str": m.group(4)}

# Gather and parse architectural files
entries = []
for fname in os.listdir(ARCH_DIR):
    if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
        meta = parse_filename(fname)
        if meta:
            entries.append(meta)
if not entries:
    st.error(f"No valid architectural images found in: {ARCH_DIR}")
    st.stop()

# ---------------------------
# Sidebar Inputs
# ---------------------------
st.sidebar.header("Configuration")
cmu_options = sorted({e['cmu'] for e in entries})
selected_cmu = st.sidebar.selectbox("Wall thickness (CMU)", cmu_options)

dims_options = sorted({e['dims_str'] for e in entries if e['cmu'] == selected_cmu})
selected_dims = st.sidebar.selectbox("Outer structual dimensions", dims_options)

x_val = st.sidebar.number_input("f'm: Prism strength(psi)", value=0.0, step=1.0)
y_val = st.sidebar.number_input("fy: Rebar's yield stregnth (psi) ", value=0.0, step=1.0)

generate = st.sidebar.button("Generate Structural Layout")

# ---------------------------
# Match and Display Architectural Input
# ---------------------------
match = next(
    (e for e in entries if e['cmu'] == selected_cmu and e['dims_str'] == selected_dims),
    None
)
if not match:
    st.warning("No matching architectural design for selected CMU and dimensions.")
    st.stop()
arch_path = os.path.join(ARCH_DIR, match['filename'])
st.subheader("Architectural Input")
arch_img = Image.open(arch_path).convert('RGB').resize((300, 300))
st.image(arch_img, caption=match['filename'], width=300)

# ---------------------------
# GAN Model Components
# ---------------------------
def downsample(filters, size, apply_batchnorm=True):
    init = tf.random_normal_initializer(0., 0.02)
    block = tf.keras.Sequential()
    block.add(
        tf.keras.layers.Conv2D(filters, size, strides=2, padding='same',
                               kernel_initializer=init, use_bias=False)
    )
    if apply_batchnorm:
        block.add(tf.keras.layers.BatchNormalization())
    block.add(tf.keras.layers.LeakyReLU())
    return block

def upsample(filters, size, apply_dropout=False):
    init = tf.random_normal_initializer(0., 0.02)
    block = tf.keras.Sequential()
    block.add(
        tf.keras.layers.Conv2DTranspose(filters, size, strides=2, padding='same',
                                        kernel_initializer=init, use_bias=False)
    )
    block.add(tf.keras.layers.BatchNormalization())
    if apply_dropout:
        block.add(tf.keras.layers.Dropout(0.5))
    block.add(tf.keras.layers.ReLU())
    return block

def Generator():
    img_in = tf.keras.layers.Input(shape=(256, 256, 3))
    txt_in = tf.keras.layers.Input(shape=(2,))
    x_txt = tf.keras.layers.Dense(256*256, activation='relu')(txt_in)
    x_txt = tf.keras.layers.Reshape((256, 256, 1))(x_txt)
    fused = tf.keras.layers.Concatenate()([img_in, x_txt])
    d1 = downsample(64, 4, apply_batchnorm=False)(fused)
    d2 = downsample(128, 4)(d1)
    d3 = downsample(256, 4)(d2)
    d4 = downsample(512, 4)(d3)
    d5 = downsample(512, 4)(d4)
    d6 = downsample(512, 4)(d5)
    d7 = downsample(512, 4)(d6)
    d8 = downsample(512, 4)(d7)
    u1 = upsample(512, 4, apply_dropout=True)(d8)
    u1 = tf.keras.layers.Concatenate()([u1, d7])
    u2 = upsample(512, 4)(u1)
    u2 = tf.keras.layers.Concatenate()([u2, d6])
    u3 = upsample(512, 4)(u2)
    u3 = tf.keras.layers.Concatenate()([u3, d5])
    u4 = upsample(512, 4)(u3)
    u4 = tf.keras.layers.Concatenate()([u4, d4])
    u5 = upsample(256, 4)(u4)
    u5 = tf.keras.layers.Concatenate()([u5, d3])
    u6 = upsample(128, 4)(u5)
    u6 = tf.keras.layers.Concatenate()([u6, d2])
    u7 = upsample(64, 4)(u6)
    u7 = tf.keras.layers.Concatenate()([u7, d1])
    out = tf.keras.layers.Conv2DTranspose(
        3, 4, strides=2, padding='same',
        kernel_initializer=tf.keras.initializers.RandomNormal(0., 0.02),
        activation='tanh'
    )(u7)
    return tf.keras.Model(inputs=[img_in, txt_in], outputs=out)

@st.cache_resource
def load_generator():
    gen = Generator()
    ckpt = tf.train.Checkpoint(generator=gen)
    latest_ckpt = tf.train.latest_checkpoint(CHECKPOINT_DIR)
    if latest_ckpt:
        ckpt.restore(latest_ckpt).expect_partial()
    gen.trainable = False
    return gen

generator = load_generator()

def preprocess_image(img: Image.Image):
    return (np.array(img.resize((256, 256))).astype(np.float32) / 127.5) - 1

# ---------------------------
# Run Model Once on Generate
# ---------------------------
if generate:
    if x_val == 0.0 and y_val == 0.0:
        st.warning("Enter non-zero X and Y to generate layout.")
    else:
        with st.spinner("Running model..."):
            inp = preprocess_image(Image.open(arch_path).convert('RGB'))[None, ...]
            txt = np.array([x_val, y_val], dtype=np.float32)[None, ...]
            gen_out = generator([inp, txt], training=False)[0]
            disp = ((gen_out + 1) * 127.5).numpy().astype(np.uint8)
            # store in session
            st.session_state['disp_image'] = disp

# ---------------------------
# Display Generated Layout & Rebar Spacing Calculator
# ---------------------------
if 'disp_image' in st.session_state:
    st.subheader("Generated Structural Layout")
    out_img = Image.fromarray(st.session_state['disp_image']).resize((300, 300))
    st.image(out_img, width=300)

    # ---------------------------
    # Rebar Spacing Calculator
    # ---------------------------
    st.subheader("Rebar Spacing Calculator")
    L_ft = st.number_input("Clear wall length L (ft)", value=0.0, step=0.1, key='calc_L')
    C = st.number_input("Cover distance C (in)", value=2.0, step=0.25, key='calc_C')
    n = st.number_input("Number of vertical bars n", min_value=2, value=2, step=1, key='calc_n')
    if st.button("Calculate Spacing", key='calc_button'):
        if n <= 1:
            st.error("n must be greater than 1 to calculate spacing.")
        else:
            L_in = L_ft * 12
            s_in = (L_in - 2 * C) / (n - 1)
            s_ft = s_in / 12
            st.markdown(f"**Calculated spacing s:** {s_ft:.2f} ft")


