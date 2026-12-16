from pathlib import Path
from zipfile import ZipFile
import time

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split

SEED = 42
BATCH_SIZE = 64
IMG_SIZE = 96
AUTOTUNE = tf.data.AUTOTUNE

LOCAL_ZIP = Path('histopathologic-cancer-detection.zip')
COLAB_ZIP = Path('/content/histopathologic-cancer-detection.zip')
# Prefer an already-extracted folder, so deleting the 6 GB ZIP afterwards is fine.
_candidates = [LOCAL_ZIP, COLAB_ZIP]
ZIP_PATH = next((z for z in _candidates if z.with_suffix('').exists()),
                next((z for z in _candidates if z.exists()), COLAB_ZIP))
DATA_DIR = ZIP_PATH.with_suffix('')

if not DATA_DIR.exists():
    if not ZIP_PATH.exists():
        raise FileNotFoundError(f'Upload the Kaggle competition ZIP to {ZIP_PATH}')
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with ZipFile(ZIP_PATH) as archive:
        archive.extractall(DATA_DIR)

for archive_name in ('train.zip', 'test.zip', 'train_labels.csv.zip'):
    archive_path = DATA_DIR / archive_name
    if archive_path.exists() and not (DATA_DIR / archive_path.stem).exists():
        with ZipFile(archive_path) as archive:
            archive.extractall(DATA_DIR)

IMAGE_DIR = DATA_DIR / 'train'
LABELS_PATH = DATA_DIR / 'train_labels.csv'
CACHE_DIR = Path('cache')
MODEL_DIR = Path('models')
LOG_DIR = Path('logs')
for folder in (CACHE_DIR, MODEL_DIR, LOG_DIR):
    folder.mkdir(exist_ok=True)

tf.keras.utils.set_random_seed(SEED)
GPUS = tf.config.list_physical_devices('GPU')
print('TensorFlow:', tf.__version__)
if GPUS:
    # Mixed precision roughly doubles speed on Colab T4/A100 GPUs.
    # Every model's final layer must use dtype='float32' (done in the builders below).
    tf.keras.mixed_precision.set_global_policy('mixed_float16')
    print('GPU:', GPUS, '| mixed precision on')
else:
    print('WARNING: no GPU found. In Colab: Runtime > Change runtime type > T4 GPU.')

# %% ------------------------------------------------------------- Labels and Checks
labels = pd.read_csv(LABELS_PATH, dtype={'id': str})
labels = labels[['id', 'label']].drop_duplicates('id')
labels['label'] = labels['label'].astype(int)
labels['path'] = labels['id'].map(lambda image_id: str(IMAGE_DIR / f'{image_id}.tif'))

assert not labels.isna().any().any()
assert labels['id'].is_unique
assert set(labels['label'].unique()) == {0, 1}
missing = labels.loc[~labels['path'].map(lambda p: Path(p).exists())]
print('Images:', len(labels), '| Missing:', len(missing))
assert missing.empty, 'Some labelled image files are missing.'
print(labels['label'].value_counts(normalize=True).round(3))


# %% ---------------------------------------------------------------- Splits
# The whole project uses ONE stratified 50,000-image subset of the 220k labelled
# images. Every split below is cut from these 50k, and no other image is used anywhere.
SUBSET_SIZE = 50_000
subset_df, _ = train_test_split(
    labels, train_size=SUBSET_SIZE, stratify=labels['label'], random_state=SEED)

# 70/15/15 stratified split of the subset: 35,000 / 7,500 / 7,500.
train_df, holdout_df = train_test_split(
    subset_df, test_size=0.30, stratify=subset_df['label'], random_state=SEED)
val_df, test_df = train_test_split(
    holdout_df, test_size=0.50, stratify=holdout_df['label'], random_state=SEED)

# Label budgets for Experiment 2: 10% and 1% of the training split (3,500 and 350).
train_10_df, _ = train_test_split(
    train_df, train_size=0.10, stratify=train_df['label'], random_state=SEED)
train_1_df, _ = train_test_split(
    train_10_df, train_size=0.10, stratify=train_10_df['label'], random_state=SEED)

train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)
train_10_df = train_10_df.reset_index(drop=True)
train_1_df = train_1_df.reset_index(drop=True)

# With only 50k images, sweeps and final training use the same 35k training split.
sweep_df = train_df

assert len(train_df) + len(val_df) + len(test_df) == SUBSET_SIZE
for a, b in [(train_df, val_df), (train_df, test_df), (val_df, test_df)]:
    assert set(a.id).isdisjoint(b.id)

# The classes are about 60/40, so training uses class weights instead of
# throwing away negatives. Pass CLASS_WEIGHT to model.fit.
counts = train_df['label'].value_counts()
CLASS_WEIGHT = {c: len(train_df) / (2 * counts[c]) for c in (0, 1)}
print('Class weights:', {k: round(v, 3) for k, v in CLASS_WEIGHT.items()})

summary = pd.DataFrame({
    name: frame['label'].value_counts()
    for name, frame in [('train', train_df), ('validation', val_df), ('test', test_df),
                        ('train_10pct', train_10_df), ('train_1pct', train_1_df)]
}).T
summary.columns = ['negative', 'positive']
summary['total'] = summary.sum(axis=1)
print(summary)


# %% ---------------------------------------------------------------- EDA
summary.loc[['train', 'validation', 'test'], ['negative', 'positive']].plot(
    kind='bar', stacked=True, title='Class counts by split', ylabel='Images', figsize=(7, 4))
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

samples = pd.concat([train_df[train_df.label == c].sample(8, random_state=SEED) for c in (0, 1)])
fig, axes = plt.subplots(2, 8, figsize=(16, 4))
for axis, row in zip(axes.flat, samples.itertuples()):
    image = np.asarray(Image.open(row.path).convert('RGB'))
    axis.imshow(image)
    # Draw the centre 32x32 region that decides the label.
    axis.add_patch(plt.Rectangle((32, 32), 32, 32, fill=False, edgecolor='lime', linewidth=1))
    axis.set_title(f'label={row.label}')
    axis.axis('off')
plt.tight_layout()
plt.show()

# %% ----------------------------------------------------------------Input Pipeline
def read_tif(path):
    """Read one TIFF as uint8 RGB. TensorFlow cannot decode TIFF, so Pillow does it."""
    path = path.decode() if isinstance(path, bytes) else path
    with Image.open(path) as image:
        return np.asarray(image.convert('RGB'), dtype=np.uint8)


def load_uint8(path):
    image = tf.numpy_function(read_tif, [path], tf.uint8)
    image.set_shape((IMG_SIZE, IMG_SIZE, 3))
    return image


def to_float(image):
    return tf.image.convert_image_dtype(image, tf.float32)   # [0, 1]


def augment(image):
    """Training-only. Tissue has no fixed orientation, so flips and 90-degree turns are safe."""
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.rot90(image, tf.random.uniform([], 0, 4, dtype=tf.int32))
    image = tf.image.random_brightness(image, 0.08)
    image = tf.image.random_contrast(image, 0.9, 1.1)
    image = tf.image.random_saturation(image, 0.9, 1.1)
    image = tf.image.random_hue(image, 0.03)
    return tf.clip_by_value(image, 0.0, 1.0)


def make_dataset(frame, training=False, cache_name=None, augment_images=True,
                 shuffle_buffer=20_000, batch_size=BATCH_SIZE):
    """Labelled dataset of (image in [0, 1], label).

    Order: decode -> cache (uint8) -> shuffle -> float -> augment -> batch -> prefetch.
    Caching uint8 instead of float32 makes the cache four times smaller.
    Shuffling after the cache gives a new order every epoch.
    cache_name=None means no cache; cache_name='' means cache in RAM.
    Non-training datasets keep the row order of `frame`, so predictions line up with frame.label.
    """
    dataset = tf.data.Dataset.from_tensor_slices(
        (frame['path'].values, frame['label'].values.astype('float32')))
    dataset = dataset.map(lambda p, y: (load_uint8(p), y), num_parallel_calls=AUTOTUNE)
    if cache_name is not None:
        dataset = dataset.cache(str(CACHE_DIR / cache_name) if cache_name else '')
    if training:
        dataset = dataset.shuffle(min(shuffle_buffer, len(frame)), seed=SEED,
                                  reshuffle_each_iteration=True)
    dataset = dataset.map(lambda x, y: (to_float(x), y), num_parallel_calls=AUTOTUNE)
    if training and augment_images:
        dataset = dataset.map(lambda x, y: (augment(x), y), num_parallel_calls=AUTOTUNE)
    return dataset.batch(batch_size).prefetch(AUTOTUNE)


def make_unlabelled_dataset(paths, cache_name=None, noise_std=0.0, shuffle_buffer=20_000):
    """(input, target) pairs for autoencoder pretraining. noise_std > 0 gives a denoising AE."""
    dataset = tf.data.Dataset.from_tensor_slices(np.asarray(paths))
    dataset = dataset.map(load_uint8, num_parallel_calls=AUTOTUNE)
    if cache_name is not None:
        dataset = dataset.cache(str(CACHE_DIR / cache_name) if cache_name else '')
    dataset = dataset.shuffle(min(shuffle_buffer, len(paths)), seed=SEED,
                              reshuffle_each_iteration=True)
    dataset = dataset.map(to_float, num_parallel_calls=AUTOTUNE)
    dataset = dataset.map(lambda x: augment(x), num_parallel_calls=AUTOTUNE)
    if noise_std > 0:
        dataset = dataset.map(
            lambda x: (tf.clip_by_value(x + tf.random.normal(tf.shape(x), stddev=noise_std), 0., 1.), x),
            num_parallel_calls=AUTOTUNE)
    else:
        dataset = dataset.map(lambda x: (x, x), num_parallel_calls=AUTOTUNE)
    return dataset.batch(BATCH_SIZE).prefetch(AUTOTUNE)


# Disk caches (uint8): train ~1 GB, val/test ~0.2 GB each.
train_ds = make_dataset(train_df, training=True, cache_name='train')
sweep_ds = train_ds   # same 35k images, same cache
train_10_ds = make_dataset(train_10_df, training=True, cache_name='')   # small: RAM cache
train_1_ds = make_dataset(train_1_df, training=True, cache_name='')
val_ds = make_dataset(val_df, cache_name='val')
test_ds = make_dataset(test_df, cache_name='test')

# Check a few batches on an UNCACHED copy. Reading part of a cached dataset
# leaves the cache unfinished, and TensorFlow throws it away.
check_ds = make_dataset(train_df.head(256), training=True)
images, batch_labels = next(iter(check_ds))
assert images.shape[1:] == (IMG_SIZE, IMG_SIZE, 3)
assert 0.0 <= float(tf.reduce_min(images)) and float(tf.reduce_max(images)) <= 1.0
assert set(batch_labels.numpy()).issubset({0.0, 1.0})
print('Batch shape:', images.shape)


# %% ---------------------------------------------------------------- Aytekin: per-channel normalization
# The proposal promises per-channel normalization. It lives inside the models
# (as a layer), so the pipeline stays [0, 1] for everyone, including the
# autoencoder targets and EfficientNet, which needs its own scaling.
def channel_stats(frame, n=3_000):
    sample = frame.sample(min(n, len(frame)), random_state=SEED)
    stack = np.stack([read_tif(p) for p in sample['path']]).astype(np.float32) / 255.0
    return stack.mean(axis=(0, 1, 2)), stack.std(axis=(0, 1, 2))


CHANNEL_MEAN, CHANNEL_STD = channel_stats(train_df)
print('Channel mean:', CHANNEL_MEAN.round(3), '| std:', CHANNEL_STD.round(3))


def normalization_layer():
    return tf.keras.layers.Normalization(mean=CHANNEL_MEAN, variance=CHANNEL_STD ** 2)


# %% ---------------------------------------------------------------- Shared training helpers
class EpochTimer(tf.keras.callbacks.Callback):
    def on_train_begin(self, logs=None):
        self.epoch_times = []

    def on_epoch_begin(self, epoch, logs=None):
        self._start = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.epoch_times.append(time.perf_counter() - self._start)


def make_optimizer(name='adam', lr=1e-3, weight_decay=1e-4):
    if name == 'adam':
        return tf.keras.optimizers.Adam(lr)
    if name == 'adamw':
        return tf.keras.optimizers.AdamW(lr, weight_decay=weight_decay)
    if name == 'sgd':
        return tf.keras.optimizers.SGD(lr, momentum=0.9, nesterov=True)
    raise ValueError(f'Unknown optimizer: {name}')


def compile_classifier(model, optimizer='adam', lr=1e-3):
    model.compile(
        optimizer=make_optimizer(optimizer, lr),
        loss='binary_crossentropy',
        metrics=[tf.keras.metrics.AUC(name='auc'),
                 tf.keras.metrics.BinaryAccuracy(name='accuracy'),
                 tf.keras.metrics.Precision(name='precision'),
                 tf.keras.metrics.Recall(name='recall')])
    return model


def fit_classifier(model, train_data, name, epochs=30, patience=5, class_weight=None):
    """Same callbacks for every experiment. Selection uses val_ds only."""
    timer = EpochTimer()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor='val_auc', mode='max', patience=patience,
                                         restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_auc', mode='max', factor=0.5,
                                             patience=2, min_lr=1e-6),
        tf.keras.callbacks.ModelCheckpoint(str(MODEL_DIR / f'{name}.keras'), monitor='val_auc',
                                           mode='max', save_best_only=True),
        tf.keras.callbacks.CSVLogger(str(LOG_DIR / f'{name}.csv')),
        timer,
    ]
    history = model.fit(train_data, validation_data=val_ds, epochs=epochs,
                        class_weight=class_weight, callbacks=callbacks, verbose=2)
    info = {
        'name': name,
        'params': model.count_params(),
        'epochs_run': len(timer.epoch_times),
        'sec_per_epoch': float(np.mean(timer.epoch_times[1:] or timer.epoch_times)),  # epoch 1 fills the cache
        'best_val_auc': float(max(history.history['val_auc'])),
    }
    print(info)
    return history, info


def plot_history(history, title):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    for axis, metric in zip(axes, ('loss', 'auc')):
        axis.plot(history.history[metric], label='train')
        axis.plot(history.history[f'val_{metric}'], label='validation')
        axis.set_title(f'{title}: {metric}')
        axis.set_xlabel('epoch')
        axis.legend()
    plt.tight_layout()
    plt.show()

# %% ---------------------------------------------------------------- Custom CNN
# The encoder and the head are separate functions so Syeda's autoencoder can
# reuse exactly the same conv blocks.
BASE_CNN_CONFIG = dict(blocks=3, filters=32, kernel=3, dense=256,
                       norm='batch', dropout=0.3, l2=0.0)


def norm_layer(kind):
    if kind == 'batch':
        return tf.keras.layers.BatchNormalization()
    if kind == 'layer':
        return tf.keras.layers.LayerNormalization()
    return tf.keras.layers.Identity()


def build_encoder(blocks=3, filters=32, kernel=3, norm='batch', dropout=0.3, l2=0.0, **_):
    reg = tf.keras.regularizers.l2(l2) if l2 else None
    inputs = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = normalization_layer()(inputs)
    for i in range(blocks):
        f = filters * 2 ** i
        for _ in range(2):
            # Each conv gets norm + ReLU. In the proposal the second conv had no
            # activation, so the two convs collapsed into one linear layer.
            x = tf.keras.layers.Conv2D(f, kernel, padding='same', use_bias=(norm is None),
                                       kernel_regularizer=reg)(x)
            x = norm_layer(norm)(x)
            x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.MaxPooling2D()(x)
        if dropout:
            x = tf.keras.layers.Dropout(dropout)(x)
    return tf.keras.Model(inputs, x, name='encoder')


def add_head(encoder, dense=256, dropout=0.3, l2=0.0, freeze_encoder=False, **_):
    reg = tf.keras.regularizers.l2(l2) if l2 else None
    encoder.trainable = not freeze_encoder
    inputs = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3))
    # training=False keeps BatchNorm in inference mode while the encoder is frozen.
    x = encoder(inputs, training=False) if freeze_encoder else encoder(inputs)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(dense, activation='relu', kernel_regularizer=reg)(x)
    if dropout:
        x = tf.keras.layers.Dropout(dropout)(x)
    outputs = tf.keras.layers.Dense(1, activation='sigmoid', dtype='float32')(x)
    return tf.keras.Model(inputs, outputs)


def build_custom_cnn(**config):
    cfg = {**BASE_CNN_CONFIG, **config}
    return add_head(build_encoder(**cfg), **cfg)


# One factor at a time from the baseline, as in the proposal.
# Augmentation on/off: pass a sweep dataset built with augment_images=False.
SWEEP = {
    'blocks': [2, 3, 4],
    'filters': [16, 32, 64],
    'kernel': [3, 5],
    'dense': [64, 256],
    'norm': [None, 'batch', 'layer'],
    'dropout': [0.0, 0.3, 0.5],
    'l2': [0.0, 1e-4],
}
OPTIMIZERS = [('sgd', 1e-3), ('adam', 1e-3), ('adam', 1e-4), ('adamw', 1e-3)]

# sweep_results = []
# for factor, values in SWEEP.items():
#     for value in values:
#         tf.keras.utils.set_random_seed(SEED)
#         model = compile_classifier(build_custom_cnn(**{factor: value}))
#         _, info = fit_classifier(model, sweep_ds, f'cnn_{factor}_{value}', epochs=15,
#                                  class_weight=CLASS_WEIGHT)
#         sweep_results.append({'factor': factor, 'value': value, **info})
# pd.DataFrame(sweep_results).sort_values('best_val_auc', ascending=False)
#
# BEST_CNN_CONFIG = {...}   # fill in from the sweep
# custom_model = compile_classifier(build_custom_cnn(**BEST_CNN_CONFIG))
# custom_history, custom_info = fit_classifier(custom_model, train_ds, 'custom_cnn_final',
#                                              class_weight=CLASS_WEIGHT)

# %% ----------------------------------------------------------------  convolutional autoencoder
def build_decoder(encoder, blocks=3, filters=32, kernel=3, norm='batch', **_):
    inputs = tf.keras.Input(encoder.output_shape[1:])
    x = inputs
    for i in reversed(range(blocks)):
        x = tf.keras.layers.UpSampling2D()(x)
        x = tf.keras.layers.Conv2D(filters * 2 ** i, kernel, padding='same', use_bias=(norm is None))(x)
        x = norm_layer(norm)(x)
        x = tf.keras.layers.ReLU()(x)
    outputs = tf.keras.layers.Conv2D(3, 3, padding='same', activation='sigmoid', dtype='float32')(x)
    return tf.keras.Model(inputs, outputs, name='decoder')


def build_autoencoder(**config):
    # No dropout in the encoder during pretraining; it only blurs reconstructions.
    cfg = {**BASE_CNN_CONFIG, **config, 'dropout': 0.0}
    encoder = build_encoder(**cfg)
    decoder = build_decoder(encoder, **cfg)
    inputs = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3))
    autoencoder = tf.keras.Model(inputs, decoder(encoder(inputs)), name='autoencoder')
    autoencoder.compile(optimizer=make_optimizer('adam', 1e-3), loss='mse')
    return autoencoder, encoder

# Pretraining ignores labels but stays inside the 50k subset: only the 35k training
# images. Never use val_df or test_df images here.
# ae_paths = list(train_df['path'])
# ae_ds = make_unlabelled_dataset(ae_paths, cache_name='ae_pretrain')            # plain AE
# dae_ds = make_unlabelled_dataset(ae_paths, cache_name='ae_pretrain', noise_std=0.05)  # denoising
# autoencoder, encoder = build_autoencoder(**BEST_CNN_CONFIG)
# autoencoder.fit(ae_ds, epochs=20, callbacks=[tf.keras.callbacks.EarlyStopping('loss', patience=3)])
# encoder.save_weights(str(MODEL_DIR / 'ae_encoder.weights.h5'))
#
# Label-budget comparison (each run starts from a fresh model):
# budgets = {'1%': train_1_ds, '10%': train_10_ds, '100%': train_ds}
# for budget, data in budgets.items():
#     for init in ('random', 'pretrained_frozen', 'pretrained_finetuned'):
#         enc = build_encoder(**{**BEST_CNN_CONFIG, 'dropout': 0.0})
#         if init != 'random':
#             enc.load_weights(str(MODEL_DIR / 'ae_encoder.weights.h5'))
#         model = add_head(enc, **BEST_CNN_CONFIG, freeze_encoder=(init == 'pretrained_frozen'))
#         lr = 1e-4 if init == 'pretrained_finetuned' else 1e-3
#         compile_classifier(model, lr=lr)
#         fit_classifier(model, data, f'ae_{init}_{budget}', class_weight=CLASS_WEIGHT)


def show_reconstructions(autoencoder, frame, n=8):
    batch = np.stack([read_tif(p) for p in frame['path'].head(n)]).astype(np.float32) / 255.0
    recon = autoencoder.predict(batch, verbose=0)
    fig, axes = plt.subplots(2, n, figsize=(2 * n, 4))
    for i in range(n):
        axes[0, i].imshow(batch[i]); axes[0, i].axis('off')
        axes[1, i].imshow(recon[i]); axes[1, i].axis('off')
    axes[0, 0].set_title('original', loc='left'); axes[1, 0].set_title('reconstruction', loc='left')
    plt.tight_layout()
    plt.show()


# %% ---------------------------------------------------------------- EfficientNetB0
def build_efficientnet(mode='scratch', img_size=128, dropout=0.2):
    """mode: 'scratch' (3a), 'frozen' (3b) or 'finetune' (3c, call after training 'frozen')."""
    inputs = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = tf.keras.layers.Resizing(img_size, img_size)(inputs)
    # Keras EfficientNet has its own rescaling inside and expects pixels in 0-255.
    # Our pipeline gives 0-1, so scale back up. Without this the ImageNet weights
    # see almost black images.
    x = tf.keras.layers.Rescaling(255.0)(x)
    base = tf.keras.applications.EfficientNetB0(
        include_top=False, weights=None if mode == 'scratch' else 'imagenet',
        input_shape=(img_size, img_size, 3))
    base.trainable = (mode == 'scratch')
    x = base(x, training=False) if mode != 'scratch' else base(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    outputs = tf.keras.layers.Dense(1, activation='sigmoid', dtype='float32')(x)
    return tf.keras.Model(inputs, outputs, name=f'efficientnetb0_{mode}_{img_size}')


def unfreeze_top(model, n_layers=40):
    """For 3c: unfreeze the top n layers of the base, keep BatchNorm frozen."""
    base = next(layer for layer in model.layers if layer.name.startswith('efficientnetb0'))
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers[-n_layers:]:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    return model


# 3a: eff_a = compile_classifier(build_efficientnet('scratch'), lr=1e-3)
#     fit_classifier(eff_a, train_ds, 'effnet_3a_scratch', class_weight=CLASS_WEIGHT)
# 3b: eff_b = compile_classifier(build_efficientnet('frozen'), lr=1e-3)
#     fit_classifier(eff_b, train_ds, 'effnet_3b_frozen', epochs=10, class_weight=CLASS_WEIGHT)
# 3c: eff_c = unfreeze_top(eff_b)          # start from the trained 3b head
#     compile_classifier(eff_c, lr=1e-5)   # recompile after changing trainable
#     fit_classifier(eff_c, train_ds, 'effnet_3c_finetune', class_weight=CLASS_WEIGHT)
# Repeat with img_size=224 and report the extra time per epoch.


# %% ---------------------------------------------------------------- Evaluation
from sklearn.metrics import (roc_auc_score, roc_curve, accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay)


def predict_proba(model, dataset):
    return model.predict(dataset, verbose=0).ravel()


def choose_threshold(y_true, y_prob, min_recall=None):
    """Picked on validation only. Default: Youden's J. With min_recall, the highest
    threshold that still reaches that recall (a missed tumour costs more)."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    if min_recall is not None:
        ok = np.where(tpr >= min_recall)[0]
        return float(thresholds[ok[0]])
    return float(thresholds[np.argmax(tpr - fpr)])


def inference_ms_per_1000(model, dataset, n_images):
    # Warm up on dummy data; .take() on a cached dataset would discard the cache.
    model.predict(np.zeros((BATCH_SIZE, IMG_SIZE, IMG_SIZE, 3), np.float32), verbose=0)
    start = time.perf_counter()
    model.predict(dataset, verbose=0)
    return (time.perf_counter() - start) / n_images * 1000 * 1000


def evaluate_models(final_models, min_recall=None):
    """final_models: {'Custom CNN': model, ...}. Uses test_ds once per model."""
    rows, roc_data = [], {}
    y_val, y_test = val_df['label'].values, test_df['label'].values
    for name, model in final_models.items():
        threshold = choose_threshold(y_val, predict_proba(model, val_ds), min_recall)
        p_test = predict_proba(model, test_ds)
        y_pred = (p_test >= threshold).astype(int)
        rows.append({
            'model': name,
            'roc_auc': roc_auc_score(y_test, p_test),
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'threshold': threshold,
            'params': model.count_params(),
            'ms_per_1000_images': inference_ms_per_1000(model, test_ds, len(test_df)),
        })
        roc_data[name] = (y_pred, p_test)
    results = pd.DataFrame(rows).set_index('model').round(4)

    plt.figure(figsize=(6, 5))
    for name, (_, p_test) in roc_data.items():
        fpr, tpr, _ = roc_curve(y_test, p_test)
        plt.plot(fpr, tpr, label=f'{name} (AUC {roc_auc_score(y_test, p_test):.3f})')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=0.8)
    plt.xlabel('False positive rate'); plt.ylabel('True positive rate'); plt.legend()
    plt.title('ROC on held-out test split')
    plt.show()

    fig, axes = plt.subplots(1, len(roc_data), figsize=(4 * len(roc_data), 3.5), squeeze=False)
    for axis, (name, (y_pred, _)) in zip(axes[0], roc_data.items()):
        ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred), display_labels=['normal', 'tumour']).plot(
            ax=axis, colorbar=False)
        axis.set_title(name)
    plt.tight_layout()
    plt.show()
    return results, roc_data


def show_errors(name, roc_data, n=8):
    y_pred, p_test = roc_data[name]
    y_test = test_df['label'].values
    for kind, mask in [('False negatives', (y_test == 1) & (y_pred == 0)),
                       ('False positives', (y_test == 0) & (y_pred == 1))]:
        idx = np.where(mask)[0]
        idx = idx[np.argsort(np.abs(p_test[idx] - y_test[idx]))[::-1][:n]]   # most confident mistakes
        fig, axes = plt.subplots(1, n, figsize=(2 * n, 2.4))
        for axis, i in zip(axes, idx):
            axis.imshow(read_tif(test_df['path'][i])); axis.set_title(f'p={p_test[i]:.2f}'); axis.axis('off')
        fig.suptitle(f'{name}: {kind}')
        plt.tight_layout()
        plt.show()


def run_seeds(build_fn, train_data, name, seeds=(42, 7, 2026), **fit_kwargs):
    """Reliability check: same configuration, three seeds, mean and std of val AUC."""
    aucs = []
    for seed in seeds:
        tf.keras.utils.set_random_seed(seed)
        _, info = fit_classifier(build_fn(), train_data, f'{name}_seed{seed}', **fit_kwargs)
        aucs.append(info['best_val_auc'])
    return float(np.mean(aucs)), float(np.std(aucs))


# final_models = {'Custom CNN': custom_model, 'AE fine-tuned': ae_model,
#                 'EffNet 3a': eff_a, 'EffNet 3b': eff_b, 'EffNet 3c': eff_c}
# results, roc_data = evaluate_models(final_models, min_recall=0.95)
# results
# show_errors('EffNet 3c', roc_data)
