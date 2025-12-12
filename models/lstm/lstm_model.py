import tensorflow as tf
from tensorflow.keras import layers, models

# Configuration
MAX_FRAMES = 50       # We look at up to 50 frames per video
FEATURE_SIZE = 2048   # The output size from Xception/Inception

def build_lstm_model():
    # 1. Define the Input
    # Shape is (None, 2048). 'None' means the video can have any number of frames.
    # We use Masking so the model ignores empty data if a video is short.
    model = models.Sequential()
    
    model.add(layers.Masking(mask_value=0.0, input_shape=(None, FEATURE_SIZE)))
    
    # 2. The LSTM Layer (The Temporal Brain)
    # units=256: The "memory capacity" of the layer.
    # return_sequences=False: We only want ONE answer at the end of the video, not an answer for every frame.
    # dropout=0.5: Randomly turn off neurons during training to prevent overfitting.
    model.add(layers.LSTM(units=256, return_sequences=False, dropout=0.5))
    
    # 3. Dense Layer (Reasoning)
    # A standard neural network layer to interpret what the LSTM found.
    model.add(layers.Dense(128, activation='relu'))
    model.add(layers.Dropout(0.5))
    
    # 4. Output Layer (The Verdict)
    # sigmoid: Squashes the result between 0 and 1.
    # < 0.5 = Real, > 0.5 = Fake
    model.add(layers.Dense(1, activation='sigmoid'))
    
    # 5. Compile the Model
    model.compile(
        loss='binary_crossentropy', # Standard loss for Yes/No problems
        optimizer='adam',
        metrics=['accuracy']
    )
    
    return model

if __name__ == "__main__":
    model = build_lstm_model()
    model.summary()
    print("\nModel built successfully! This is the architecture that will read your .npy files.")