# ***MNIST Digit Classification using Deep Learning***

   *This project implements a simple Artificial Neural Network (ANN) using TensorFlow and Keras to classify handwritten digits from the MNIST dataset. The model is trained on 60,000 images and tested on 10,000 images, achieving around 97% accuracy.*
### ⭐ Features

 - Load and preprocess MNIST dataset
 - Normalize image pixel values
 - Build and train a neural network model
 - Plot training/validation accuracy and loss
 - Predict digits from test images
 - Evaluate model performance

### 🧠 Model Architecture

 - Input: 28×28 grayscale image
 - Flatten Layer
 - Dense Layer: 128 neurons, ReLU
 - Dense Layer: 32 neurons, ReLU
 - Output Layer: 10 neurons, Softmax
 - Total parameters: 104,938

### 📥 Dataset Loading
<pre>
from tensorflow.keras.datasets import mnist
(X_train, y_train), (X_test, y_test) = mnist.load_data()
</pre>
### 🧹 Data Preprocessing
<pre>
X_train = X_train / 255.0
X_test = X_test / 255.0
</pre>
### 🏗️ Model Building
<pre>
model = Sequential()
model.add(Flatten(input_shape=(28,28)))
model.add(Dense(128, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(10, activation='softmax'))
</pre>
### ⚙️ Compile the Model
<pre>
model.compile(
    optimizer='Adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
</pre>
### 🏋️ Training
<pre>
history = model.fit(
    X_train, y_train,
    epochs=10,
    validation_split=0.2
)
</pre>
### 📊 Evaluation
<pre>
y_prob = model.predict(X_test)
y_pred = y_prob.argmax(axis=1)
</pre>

### Accuracy:
<pre>
from sklearn.metrics import accuracy_score
accuracy_score(y_test, y_pred)
</pre>
### 🔍 Prediction Example
<pre>
model.predict(X_test[4].reshape(1,28,28)).argmax(axis=1)
</pre>
### 🚀 Future Improvements
- Use a CNN for higher accuracy (99%+)
- Add confusion matrix and classification report
- Deploy using Streamlit or Flask
  
### 👤 Author
#### **Mantesh Swami**
