from keras.layers import LeakyReLU, GlobalMaxPooling1D
from tensorflow.keras.layers import Input, Dense, Embedding, Flatten, Reshape, Concatenate, LSTM, Bidirectional, Layer, \
    Lambda, GlobalAveragePooling1D, Conv1D, GRU, Dropout
from tensorflow.keras.models import Model
import tensorflow as tf
import numpy as np
import random
from collections import Counter
from tqdm import tqdm
import os
from keras.utils import plot_model



# ------------------------- Self-Attention -------------------------
class SelfAttention1D(Layer):
    def __init__(self, units):
        super().__init__()
        self.units = units

    def build(self, input_shape):
        self.Wq = Dense(self.units)
        self.Wk = Dense(self.units)
        self.Wv = Dense(self.units)

    def call(self, x):
        Q = self.Wq(x)
        K = self.Wk(x)
        V = self.Wv(x)

        score = tf.matmul(Q, K, transpose_b=True)
        score /= tf.math.sqrt(tf.cast(self.units, tf.float32))
        weights = tf.nn.softmax(score, axis=-1)
        context = tf.matmul(weights, V)
        return context


# ------------------------- GAN Definition -------------------------
def GAN(X_pad, y_encoded, num_classes, max_len, vocab_size, tokenizer, DB):
    def generator(z_dim, num_classes, max_len, vocab_size):
        z_input = Input(shape=(z_dim,))
        label_input = Input(shape=(1,), dtype='int32')

        label_embed = Embedding(num_classes, z_dim)(label_input)
        label_embed = Flatten()(label_embed)
        x = Concatenate()([z_input, label_embed])

        x = Dense(max_len * 128)(x)
        x = Reshape((max_len, 128))(x)
        x = SelfAttention1D(64)(x)
        x = Dense(64, activation='relu')(x)
        out = Dense(vocab_size, activation='softmax')(x)

        return Model([z_input, label_input], out, name="text_generator")

    def discriminator(num_classes, max_len, vocab_size):
        seq_input = Input(shape=(max_len, vocab_size))  # Now takes softmax-like vectors
        label_input = Input(shape=(1,), dtype='int32')

        # Broadcast label embedding
        label_embed = Embedding(num_classes, 1)(label_input)
        label_embed = Lambda(lambda x: tf.tile(x, [1, max_len, 1]))(label_embed)

        # Concatenate label with input
        x = Concatenate(axis=-1)([seq_input, label_embed])  # Shape: (N, max_len, vocab_size+1)

        x = Conv1D(128, 3, padding='same')(x)
        x = LeakyReLU(0.2)(x)
        x = Dropout(0.3)(x)

        x = SelfAttention1D(64)(x)

        x = Conv1D(256, 3, padding='same')(x)
        x = LeakyReLU(0.2)(x)

        x = GlobalMaxPooling1D()(x)
        x = Dense(64)(x)
        x = LeakyReLU(0.2)(x)
        x = Dropout(0.5)(x)

        out = Dense(1)(x)

        return Model([seq_input, label_input], out, name="discriminator")

    # Loss functions
    bce = tf.keras.losses.BinaryCrossentropy(from_logits=True)

    def d_loss_fn(logits, is_real):
        labels = tf.ones_like(logits) if is_real else tf.zeros_like(logits)
        return bce(labels, logits)

    def g_loss_fn(fake_logits):
        return bce(tf.ones_like(fake_logits), fake_logits)

    class TextSAGAN(tf.keras.Model):
        def __init__(self, gen, disc, z_dim):
            super().__init__()
            self.gen = gen
            self.disc = disc
            self.z_dim = z_dim

            self.gen_optimizer = tf.keras.optimizers.Adam(1e-4)
            self.disc_optimizer = tf.keras.optimizers.Adam(1e-4)

            self.d_loss_metric = tf.keras.metrics.Mean(name="d_loss")
            self.g_loss_metric = tf.keras.metrics.Mean(name="g_loss")

        def compile(self, d_opt, g_opt):
            super().compile()
            self.d_opt = d_opt
            self.g_opt = g_opt

        @property
        def metrics(self):
            return [self.d_loss_metric, self.g_loss_metric]

        def train_step(self, data):
            # data: ((real_x, real_labels),)
            # ((real_x, real_labels),), _, _ = data
            print(f"Data received in train_step: {type(data)}, length: {len(data)}")
            print(f"Data content: {data}")
            # ((real_x, real_labels),)= data
            real_x, real_labels = data[0]
            # (((real_x, real_labels),),) = data

            batch_size = tf.shape(real_x)[0]
            noise = tf.random.normal([batch_size, self.z_dim])

            def sample_gumbel(shape, eps=1e-20):
                U = tf.random.uniform(shape, minval=0, maxval=1)
                return -tf.math.log(-tf.math.log(U + eps) + eps)

            def gumbel_softmax_sample(logits, tau=1.2):
                gumbel_noise = sample_gumbel(tf.shape(logits))
                return tf.nn.softmax((logits + gumbel_noise) / tau)

            with tf.GradientTape() as g_tape, tf.GradientTape() as d_tape:
                # Generate fake samples
                fake_soft = self.gen([noise, real_labels], training=True)

                # fake_input = tf.argmax(gumbel_softmax_sample(fake_batch, tau=1.2), axis=-1)
                # fake_input = gumbel_softmax_sample(fake_batch, tau=0.8)
                # --- Discriminator Training ---
                # fake_input = tf.argmax(fake_batch, axis=-1)  # non-differentiable, treated as hard tokens
                # real_output = self.disc([real_x, real_labels], training=True)
                # fake_output = self.disc([tf.stop_gradient(fake_input), real_labels], training=True)

                real_soft = tf.one_hot(real_x,
                                       depth=vocab_size)  # Convert real token IDs to one-hot: (N, max_len, vocab_size)
                real_output = self.disc([real_soft, real_labels], training=True)
                fake_output = self.disc([tf.stop_gradient(fake_soft), real_labels], training=True)

                d_loss = d_loss_fn(real_output, True) + d_loss_fn(fake_output, False)

                # --- Generator Training ---
                fake_output_for_gen = self.disc([fake_soft, real_labels], training=True)
                g_loss = g_loss_fn(fake_output_for_gen)

            # Compute gradients
            d_grads = d_tape.gradient(d_loss, self.disc.trainable_variables)
            d_grads = [g if g is not None else tf.zeros_like(v) for g, v in zip(d_grads, self.disc.trainable_variables)]
            self.disc_optimizer.apply_gradients(zip(d_grads, self.disc.trainable_variables))

            g_grads = g_tape.gradient(g_loss, self.gen.trainable_variables)
            g_grads = [g if g is not None else tf.zeros_like(v) for g, v in zip(g_grads, self.gen.trainable_variables)]
            self.gen_optimizer.apply_gradients(zip(g_grads, self.gen.trainable_variables))

            self.d_loss_metric.update_state(d_loss)
            self.g_loss_metric.update_state(g_loss)

            return {"d_loss": self.d_loss_metric.result(), "g_loss": self.g_loss_metric.result()}

    # -------- Build Models --------
    z_dim = 100
    generator = generator(z_dim, num_classes, max_len, vocab_size)
    discriminator = discriminator(num_classes, max_len, vocab_size)
    os.makedirs("Model_Architectures/", exist_ok=True)
    plot_model(generator, to_file='Model_Architectures/generator_architecture.png', show_shapes=True,
               show_layer_names=True)
    plot_model(discriminator, to_file='Model_Architectures/discriminator_architecture.png', show_shapes=True,
               show_layer_names=True)

    # Initialize
    generator([tf.random.normal([1, z_dim]), tf.constant([[0]])])
    discriminator([tf.zeros((1, max_len,vocab_size), dtype=tf.int32), tf.constant([[0]])])

    # Compile
    gan = TextSAGAN(generator, discriminator, z_dim)
    gan.compile(
        d_opt=tf.keras.optimizers.Adam(4e-4),
        g_opt=tf.keras.optimizers.Adam(learning_rate=1e-4, beta_1=0.5, beta_2=0.999)
    )

    batch_size = 64
    epochs = 100  # Set your desired epoch count

    # Prepare dataset once
    subset_size = 100
    X_subset = X_pad[:subset_size]
    y_subset = y_encoded[:subset_size]

    dataset = tf.data.Dataset.from_tensor_slices((X_subset, y_subset))
    dataset = dataset.shuffle(1000).batch(batch_size)

    d_loss_history = []
    g_loss_history = []

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")
        epoch_d_loss = []
        epoch_g_loss = []

        for real_batch, label_batch in dataset:
            label_batch = tf.expand_dims(label_batch, axis=-1)
            metrics = gan.train_on_batch((real_batch, label_batch))
            epoch_d_loss.append(metrics[0])  # d_loss
            epoch_g_loss.append(metrics[1])  # g_loss

        avg_d = np.mean(epoch_d_loss)
        avg_g = np.mean(epoch_g_loss)
        d_loss_history.append(avg_d)
        g_loss_history.append(avg_g)

        # if (epoch + 1) % 50 == 0 or epoch == 0:
        print(f"Epoch {epoch + 1}: D Loss = {avg_d:.4f}, G Loss = {avg_g:.4f}")

    # -------- Oversample --------
    class_counts = Counter(y_encoded)
    max_count = max(class_counts.values())

    X_augmented = list(X_pad)
    y_augmented = list(y_encoded)

    def sample_with_temperature(probs, temperature=1.0):
        probs = np.asarray(probs).astype('float64')
        probs = np.log(probs + 1e-20) / temperature
        probs = np.exp(probs)
        probs /= np.sum(probs)
        return np.random.choice(len(probs), p=probs)

    for class_id in range(num_classes):
        current_samples = [i for i, lbl in enumerate(y_encoded) if lbl == class_id]
        needed = max_count - len(current_samples)

        for _ in tqdm(range(needed), desc=f"Generating for class {class_id}"):
            # i = random.choice(current_samples)
            # real_batch = tf.constant([X_pad[i]], dtype=tf.int32)
            # label_batch = tf.constant([[class_id]])
            #
            # batch_size = 32
            #
            # dataset = tf.data.Dataset.from_tensor_slices((X_pad, y_encoded))
            # dataset = dataset.shuffle(buffer_size=len(X_pad)).batch(batch_size)
            #
            # # gan.train_on_batch(((real_batch, label_batch),))
            # gan.train_on_batch((real_batch, label_batch))

            label_batch = tf.constant([[class_id]])
            z_noise = tf.random.normal((1, z_dim))

            generated = generator.predict([z_noise, label_batch], verbose=0)
            synthetic_ids = [sample_with_temperature(probs, temperature=0.9) for probs in generated[0]]
            X_augmented.append(synthetic_ids)
            y_augmented.append(class_id)

    os.makedirs(f"gan_metrics/{DB}/", exist_ok=True)
    np.save(f"gan_metrics/{DB}/d_loss.npy", np.array(d_loss_history))
    np.save(f"gan_metrics/{DB}/g_loss.npy", np.array(g_loss_history))

    # -------- Decode & Save --------
    index_word = {v: k for k, v in tokenizer.word_index.items()}
    texts_final = []
    for seq in X_augmented:
        words = [index_word.get(i, '') for i in seq if i != 0]
        texts_final.append(" ".join(words).strip())
    os.makedirs("data_loader/gan_text_labels/", exist_ok=True)
    np.save(f"data_loader/gan_text_labels/{DB}_gan_text.npy", np.array(texts_final))
    np.save(f"data_loader/gan_text_labels/{DB}_gan_labels.npy", np.array(y_augmented))
