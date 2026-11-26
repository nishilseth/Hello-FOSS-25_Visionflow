# visionflow/trainer.py

import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, TensorBoard
import datetime
import os


class MixUpModel(tf.keras.Model):
    """
    A Keras Model subclass that applies MixUp augmentation during training.

    MixUp trains the network on convex combinations of pairs of training
    examples and their labels. This acts as a strong regularizer, reducing
    overfitting and improving calibration on out-of-distribution samples.

    Reference: Zhang et al., "mixup: Beyond Empirical Risk Minimization"
    https://arxiv.org/abs/1710.09412
    """

    def __init__(self, *args, alpha: float = 0.2, **kwargs):
        super().__init__(*args, **kwargs)
        # alpha controls the Beta distribution used to sample the mixing coefficient.
        # Larger alpha → more aggressive mixing.
        self.alpha = alpha

    def train_step(self, data):
        images, labels = data
        batch_size = tf.shape(images)[0]

        # --- Sample the mixing coefficient λ from a Beta distribution ---
        # λ ∈ [0, 1]. When λ ≈ 1 the first sample dominates; λ ≈ 0.5 is a full mix.
        if self.alpha > 0:
            lam = float(
                tf.squeeze(
                    tf.random.stateless_binomial(
                        shape=[1],
                        seed=(tf.cast(tf.timestamp(), tf.int32), 0),
                        counts=1.0,
                        probs=0.5,
                        dtype=tf.float32,
                    )
                )
            )
            # Use numpy Beta sampling via tf.py_function for compatibility
            import numpy as np
            lam = np.random.beta(self.alpha, self.alpha)
            lam = max(lam, 1 - lam)  # Ensure dominant sample has weight ≥ 0.5
        else:
            lam = 1.0

        # --- Create a shuffled version of the batch to mix with ---
        indices = tf.random.shuffle(tf.range(batch_size))
        images_shuffled = tf.gather(images, indices)
        labels_shuffled = tf.cast(tf.gather(labels, indices), tf.float32)
        labels_float = tf.cast(labels, tf.float32)

        # --- Mix images and produce soft labels ---
        mixed_images = lam * images + (1 - lam) * images_shuffled
        # Soft labels: weighted average of one-hot vectors
        num_classes = self.output_shape[-1]
        labels_one_hot = tf.one_hot(tf.cast(labels_float, tf.int32), num_classes)
        labels_shuffled_one_hot = tf.one_hot(tf.cast(labels_shuffled, tf.int32), num_classes)
        mixed_labels = lam * labels_one_hot + (1 - lam) * labels_shuffled_one_hot

        # --- Standard forward + backward pass with soft labels ---
        with tf.GradientTape() as tape:
            logits = self(mixed_images, training=True)
            # Use categorical cross-entropy because labels are now soft
            loss = tf.keras.losses.categorical_crossentropy(
                mixed_labels, logits, from_logits=True
            )
            loss = tf.reduce_mean(loss)

        gradients = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))

        # Update metrics using the original (hard) labels for readability
        self.compiled_metrics.update_state(labels, logits)
        results = {m.name: m.result() for m in self.metrics}
        results["loss"] = loss
        return results


class Trainer:
    """
    Handles model compilation and the full training loop.

    Supports:
    - MixUp augmentation (set ``use_mixup: True`` in config)
    - TensorBoard logging
    - ModelCheckpoint (saves best model by val_accuracy)
    - EarlyStopping
    """

    def __init__(self, model: tf.keras.Model, config: dict):
        self.config = config
        self.history = None
        self.use_mixup = config.get("use_mixup", False)

        if self.use_mixup:
            print("INFO: MixUp augmentation is enabled.")
            # Re-wrap in MixUpModel using same input/output tensors
            self.model = MixUpModel(
                inputs=model.input,
                outputs=model.output,
                alpha=config.get("mixup_alpha", 0.2),
            )
        else:
            self.model = model

        optimizer = tf.keras.optimizers.Adam(
            learning_rate=self.config.get("learning_rate", 0.001)
        )
        self.model.compile(
            optimizer=optimizer,
            loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=["accuracy"],
        )
        print("Trainer initialized and model compiled.")

    def _get_callbacks(self) -> list:
        checkpoint_path = self.config.get(
            "checkpoint_path", "checkpoints/best_model.keras"
        )
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

        model_checkpoint = ModelCheckpoint(
            filepath=checkpoint_path,
            save_best_only=True,
            monitor="val_accuracy",
            mode="max",
            verbose=1,
        )

        early_stopping = EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        )

        # TensorBoard: logs go to logs/<timestamp>/ (skipped if tensorboard not installed)
        callbacks = [model_checkpoint, early_stopping]
        try:
            import tensorboard  # noqa: F401 — just check it's available
            log_dir = os.path.join(
                self.config.get("tensorboard_log_dir", "logs"),
                datetime.datetime.now().strftime("%Y%m%d-%H%M%S"),
            )
            tensorboard_callback = TensorBoard(log_dir=log_dir, histogram_freq=1)
            callbacks.append(tensorboard_callback)
            print(f"   TensorBoard logs → {log_dir}  (run: tensorboard --logdir logs)")
        except ImportError:
            print("   TensorBoard not installed — skipping. Run: pip install tensorboard")

        return callbacks

    def train(
        self,
        train_dataset: tf.data.Dataset,
        validation_dataset: tf.data.Dataset,
    ):
        """Executes the model training loop using the provided datasets."""
        print(f"Starting training for {self.config['epochs']} epochs...")
        callbacks = self._get_callbacks()

        self.history = self.model.fit(
            train_dataset,
            epochs=self.config["epochs"],
            validation_data=validation_dataset,
            callbacks=callbacks,
        )

        print("Training finished!")
        return self.history

