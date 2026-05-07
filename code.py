# Import libraries
import os
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LeakyReLU
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import load_img
from tensorflow.keras.preprocessing.image import img_to_array

# -----------------------------
# Step 1: Load Images
# -----------------------------

dataset = []

folder = "Images"

IMG_SIZE = 64

# Read all images from folder
for file in os.listdir(folder):
    path = os.path.join(folder, file)
    try:
        # Resize image
        img = load_img(path, target_size=(IMG_SIZE, IMG_SIZE))

        # Convert image to array
        img = img_to_array(img)

        # Normalize image
        img = (img - 127.5) / 127.5

        dataset.append(img)

    except:
        pass

# Convert into numpy array
X_train = np.array(dataset)

# Flatten images
X_train = X_train.reshape(X_train.shape[0], -1)

print("Dataset Shape:", X_train.shape)

# -----------------------------
# Step 2: Parameters
# -----------------------------

IMAGE_DIM = X_train.shape[1]

NOISE_DIM = 100

BATCH_SIZE = 32

EPOCHS = 500

# -----------------------------
# Step 3: Generator Model
# -----------------------------

generator = Sequential()

generator.add(Dense(256, input_dim=NOISE_DIM))
generator.add(LeakyReLU(alpha=0.2))

generator.add(Dense(512))
generator.add(LeakyReLU(alpha=0.2))

generator.add(Dense(IMAGE_DIM, activation='tanh'))

# -----------------------------
# Step 4: Discriminator Model
# -----------------------------

discriminator = Sequential()

discriminator.add(Dense(512, input_dim=IMAGE_DIM))
discriminator.add(LeakyReLU(alpha=0.2))

discriminator.add(Dense(256))
discriminator.add(LeakyReLU(alpha=0.2))

discriminator.add(Dense(1, activation='sigmoid'))

# Compile discriminator
discriminator.compile(
    optimizer=Adam(0.0002, 0.5),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# -----------------------------
# Step 5: Combine GAN
# -----------------------------

# Freeze discriminator
discriminator.trainable = False

gan = Sequential([generator, discriminator])

gan.compile(
    optimizer=Adam(0.0002, 0.5),
    loss='binary_crossentropy'
)

# -----------------------------
# Step 6: Create Output Folder
# -----------------------------

os.makedirs("Generated", exist_ok=True)

# -----------------------------
# Step 7: Save Generated Images
# -----------------------------

def save_images(epoch):

    noise = np.random.normal(0, 1, (9, NOISE_DIM))

    generated = generator.predict(noise, verbose=0)

    generated = generated.reshape(9, IMG_SIZE, IMG_SIZE, 3)

    # Convert back to normal image
    generated = 0.5 * generated + 0.5

    plt.figure(figsize=(6, 6))

    for i in range(9):

        plt.subplot(3, 3, i + 1)

        plt.imshow(generated[i])

        plt.axis("off")

    plt.tight_layout()

    plt.savefig(f"Generated/output_{epoch}.png")

    plt.close()

# -----------------------------
# Step 8: Train GAN
# -----------------------------

for epoch in range(EPOCHS):

    # Select random real images
    idx = np.random.randint(0, X_train.shape[0], BATCH_SIZE)

    real_images = X_train[idx]

    # Create fake images
    noise = np.random.normal(0, 1, (BATCH_SIZE, NOISE_DIM))

    fake_images = generator.predict(noise, verbose=0)

    # Labels
    real_labels = np.ones((BATCH_SIZE, 1))

    fake_labels = np.zeros((BATCH_SIZE, 1))

    # Train discriminator
    d_loss_real = discriminator.train_on_batch(
        real_images,
        real_labels
    )

    d_loss_fake = discriminator.train_on_batch(
        fake_images,
        fake_labels
    )

    # Train generator
    noise = np.random.normal(0, 1, (BATCH_SIZE, NOISE_DIM))

    valid_labels = np.ones((BATCH_SIZE, 1))

    g_loss = gan.train_on_batch(
        noise,
        valid_labels
    )

    # Print progress
    if epoch % 100 == 0:

        print("\nEpoch:", epoch)

        print("Discriminator Accuracy:", d_loss_real[1] * 100)

        print("Generator Loss:", g_loss)

        save_images(epoch)

print("\nTraining Completed")